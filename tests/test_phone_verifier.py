import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from observer.object_detection import ObjectDetection
from observer.observations import NormalizedBox
from observer.phone_verifier import (
    PhoneAppearanceVerifier, PhoneContextVerifier, PhoneProposalVerifier, VerifiedPhoneBackend,
)


class PhoneVerifierTests(unittest.TestCase):
    def test_appearance_loads_with_unicode_install_path(self):
        from observer.product_cli import FROZEN_PHONE_APPEARANCE_SHA

        original = Path(__file__).resolve().parents[1]/'models/yolo/phone-appearance.xml'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'中文 模型.xml'
            path.write_bytes(original.read_bytes())
            actual = PhoneAppearanceVerifier(path, FROZEN_PHONE_APPEARANCE_SHA)
            expected = PhoneAppearanceVerifier(original, FROZEN_PHONE_APPEARANCE_SHA)
            np.testing.assert_array_equal(actual._svm.getSupportVectors(), expected._svm.getSupportVectors())

    def test_appearance_requires_stronger_evidence_for_edge_rescue(self):
        from observer.product_cli import FROZEN_PHONE_APPEARANCE_SHA

        model = Path(__file__).resolve().parents[1]/'models/yolo/phone-appearance.xml'
        verifier = PhoneAppearanceVerifier(model, FROZEN_PHONE_APPEARANCE_SHA)
        frame = np.zeros((240, 320, 3), np.uint8)
        verifier._svm = Mock()

        def accepts(score, margin, box, previous=True):
            verifier._svm.predict.return_value = (0, np.array([[-margin]], dtype=np.float32))
            proposal = ObjectDetection('cell_phone', score, box, 'base')
            return verifier.accepts(frame, proposal, previously_accepted=previous)

        edge = NormalizedBox(.4, .86, .18, .14)
        near = NormalizedBox(.03, .84, .16, .145)
        center = NormalizedBox(.4, .4, .2, .2)
        self.assertFalse(accepts(.2, 2., center))
        self.assertFalse(accepts(.2, 2., center, False))
        self.assertFalse(accepts(.9, 2., center, False))
        self.assertFalse(accepts(.26, -.1, center))
        self.assertTrue(accepts(.92, -.4, center))
        self.assertFalse(accepts(.92, -.6, center))
        self.assertTrue(accepts(.03, 1.1, edge))
        self.assertFalse(accepts(.03, .9, edge))
        self.assertFalse(accepts(.009, 2., edge))
        self.assertFalse(accepts(.03, 1.1, edge, False))
        self.assertTrue(accepts(.14, .7, edge, False))
        self.assertFalse(accepts(.14, .5, edge, False))
        self.assertTrue(accepts(.05, .65, near))
        self.assertFalse(accepts(.05, .65, NormalizedBox(.01, .82, .21, .166)))

    def test_appearance_checks_digest_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'appearance.xml'
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, '校验失败'):
                PhoneAppearanceVerifier(path, '0'*64)

    def test_filters_phone_only_and_preserves_overlapping_person(self):
        box = NormalizedBox(.2, .2, .1, .1)
        phone = ObjectDetection('cell_phone', .9, box, 'base')
        person = ObjectDetection('person', .8, box, 'base')
        retained = ObjectDetection('cell phone', .6, NormalizedBox(.7, .4, .1, .2), 'base')
        source = Mock(model_id='base', supports_person_detection=True)
        source.detect.return_value = (phone, person, retained)
        verifier = Mock(sha256='a'*64)
        verifier.reject.side_effect = (True, False)
        backend = VerifiedPhoneBackend(source, verifier)
        frame = np.zeros((480, 640, 3), np.uint8)
        actual = backend.detect(frame, 123)
        self.assertEqual([(d.class_name, d.confidence, d.box) for d in actual],
                         [('person', .8, box), ('cell phone', .6, retained.box)])
        self.assertEqual(verifier.reject.call_count, 2)
        source.detect.assert_called_once_with(frame, 123)
        self.assertTrue(backend.supports_person_detection)
        backend.close()
        source.close.assert_called_once_with()

    def test_changed_weights_rejected_before_opencv_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.xml'
            path.write_bytes(b'changed-model')
            expected = hashlib.sha256(b'original-model').hexdigest()
            with self.assertRaisesRegex(ValueError, '校验失败'):
                PhoneProposalVerifier(path, expected)

    def test_context_veto_reviews_only_phones_accepted_by_the_first_stage(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        boxes = [NormalizedBox(x, .2, .1, .1) for x in (.15, .35, .55)]
        source = Mock(model_id='base', supports_person_detection=True)
        person = ObjectDetection('person', .9, boxes[0], 'base')
        source.detect.return_value = (
            person, *(ObjectDetection('cell_phone', .8, box, 'base') for box in boxes),
        )
        verifier = Mock(sha256='a'*64)
        verifier.reject.side_effect = (True, False, False)
        context = Mock(sha256='b'*64, negative_samples_sha256=None)
        context.reject.side_effect = (True, False)
        backend = VerifiedPhoneBackend(source, verifier, context_verifier=context)

        result = backend.detect(frame, 123)

        self.assertEqual([(item.class_name, item.box) for item in result],
                         [('person', boxes[0]), ('cell_phone', boxes[2])])
        self.assertEqual([call.args[1] for call in context.reject.call_args_list], boxes[1:])
        self.assertIn('+context-' + 'b'*12, result[1].model_id)

    def test_context_negative_samples_match_appearance_after_the_existing_verifier(self):
        import cv2

        feature_count = PhoneContextVerifier.feature_count
        samples = np.eye(2, feature_count, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp)/'verifier.xml'
            model_path.write_bytes(b'context-model')
            samples_path = Path(tmp)/'names.npz'
            np.savez_compressed(samples_path, features=samples[:1], threshold=np.float32(.75))
            model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
            samples_hash = hashlib.sha256(samples_path.read_bytes()).hexdigest()
            svm = Mock()
            svm.isTrained.return_value = True
            svm.getVarCount.return_value = feature_count
            svm.getType.return_value = cv2.ml.SVM_C_SVC
            svm.predict.return_value = (0, np.array([[-1.]], dtype=np.float32))
            with patch('observer.phone_verifier._load_svm', return_value=svm):
                context = PhoneContextVerifier(
                    model_path, model_hash, negative_samples=(samples_path, samples_hash),
                )
                self.assertEqual(context.negative_samples_sha256, samples_hash)
                self.assertTrue(context._reject_feature(samples[0]))
                self.assertFalse(context._reject_feature(samples[1]))
                np.savez_compressed(
                    samples_path, features=samples, threshold=np.array([.75, .95], np.float32),
                )
                samples_hash = hashlib.sha256(samples_path.read_bytes()).hexdigest()
                context = PhoneContextVerifier(
                    model_path, model_hash, negative_samples=(samples_path, samples_hash),
                )
                borderline = np.zeros(feature_count, dtype=np.float32)
                borderline[1:3] = (.9, np.sqrt(1 - .9**2))
                self.assertFalse(context._reject_feature(borderline))
                self.assertTrue(context._reject_feature(samples[1]))
                svm.predict.return_value = (0, np.array([[1.]], dtype=np.float32))
                self.assertTrue(context._reject_feature(samples[1]))
                with self.assertRaisesRegex(ValueError, '误报样本校验失败'):
                    PhoneContextVerifier(
                        model_path, model_hash, negative_samples=(samples_path, 'a'*64),
                    )

    def test_empty_or_zero_area_crop_retains_unknown_proposal(self):
        # No model call should turn an invalid crop into evidence of non-phone.
        verifier = PhoneProposalVerifier.__new__(PhoneProposalVerifier)
        frame = np.zeros((480, 640, 3), np.uint8)
        self.assertFalse(verifier.reject(frame, NormalizedBox(.4, .3, 0, .1)))
        self.assertFalse(verifier.reject(frame, NormalizedBox(1, 1, 0, 0)))


if __name__ == '__main__':
    unittest.main()
