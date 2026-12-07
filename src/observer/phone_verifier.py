"""Conservative, locally trained phone-proposal verification.

This stage can only remove phone proposals. It never masks a screen region or
changes another detector class, the YOLO threshold, or the tracking rules.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

from observer.models import sha256_file
from observer.object_detection import is_phone_class_name


class PhoneProposalVerifier:
    padding = 0.12
    reject_margin = 0.5
    feature_count = 1764

    def __init__(self, path: Path, expected_sha256: str):
        import cv2

        if sha256_file(path).lower() != expected_sha256.lower():
            raise ValueError('手机复核模型校验失败；未打开摄像头')
        self.sha256 = expected_sha256.lower()
        self._hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
        self._svm = cv2.ml.SVM_load(str(path))
        if (not self._svm.isTrained() or self._svm.getVarCount() != self.feature_count
                or self._svm.getType() != cv2.ml.SVM_C_SVC):
            raise ValueError('手机复核模型格式不匹配；未打开摄像头')

    def feature(self, frame, box):
        return self._crop_feature(frame, box, self.padding)

    def _crop_feature(self, frame, box, pad):
        import cv2
        import numpy as np

        h, w = frame.shape[:2]
        x, y, bw, bh = box.x, box.y, box.width, box.height
        x1, y1 = max(0, int((x-pad*bw)*w)), max(0, int((y-pad*bh)*h))
        x2 = min(w, int((x+(1+pad)*bw)*w+1))
        y2 = min(h, int((y+(1+pad)*bh)*h+1))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or bw <= 0 or bh <= 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        scale = min(64/gray.shape[1], 64/gray.shape[0])
        nw, nh = max(1, round(gray.shape[1]*scale)), max(1, round(gray.shape[0]*scale))
        canvas = np.full((64, 64), 127, np.uint8)
        canvas[(64-nh)//2:(64-nh)//2+nh, (64-nw)//2:(64-nw)//2+nw] = cv2.resize(gray, (nw, nh))
        feature = self._hog.compute(canvas).ravel()
        return feature / (np.linalg.norm(feature)+1e-8)

    def reject(self, frame, box) -> bool:
        feature = self.feature(frame, box)
        # An unusable crop is not evidence of a non-phone.
        return feature is not None and self._reject_feature(feature)

    def _reject_feature(self, feature) -> bool:
        import cv2

        _, raw = self._svm.predict(feature.reshape(1, -1), flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
        # This model's labels are -1=non-phone, +1=phone; raw sign was checked
        # against the training labels before export. The digest pins that model.
        return float(raw[0, 0]) >= self.reject_margin


class PhoneContextVerifier(PhoneProposalVerifier):
    """Review the same proposal at both the existing and the wider crop scale."""

    context_padding = .65
    feature_count = 3528

    def __init__(self, path: Path, expected_sha256: str, *,
                 negative_samples: tuple[Path, str] | None = None):
        super().__init__(path, expected_sha256)
        self.negative_samples_sha256 = None
        self._negative_features = None
        if negative_samples is None:
            return

        import numpy as np

        samples_path, samples_sha = negative_samples
        if sha256_file(samples_path).lower() != samples_sha.lower():
            raise ValueError('手机误报样本校验失败；未打开摄像头')
        with np.load(samples_path, allow_pickle=False) as samples:
            features = samples['features']
            threshold = np.asarray(samples['threshold'], dtype=np.float32)
        if (features.dtype != np.float32 or features.ndim != 2
                or not features.shape[0] or features.shape[1] != self.feature_count
                or not np.allclose(np.linalg.norm(features, axis=1), 1.0, atol=1e-5)
                or threshold.shape not in ((), (features.shape[0],))
                or not np.all((threshold > 0) & (threshold <= 1))):
            raise ValueError('手机误报样本格式不匹配；未打开摄像头')
        self.negative_samples_sha256 = samples_sha.lower()
        self._negative_features = features
        self._negative_similarity_threshold = threshold

    def feature(self, frame, box):
        import numpy as np

        wide = self._crop_feature(frame, box, self.context_padding)
        tight = self._crop_feature(frame, box, self.padding)
        if wide is None or tight is None:
            return None
        return np.concatenate((wide, tight)) / np.sqrt(np.float32(2))

    def _reject_feature(self, feature) -> bool:
        if super()._reject_feature(feature):
            return True
        if self._negative_features is None:
            return False
        # Both crop scales contribute to the comparison with known non-phones.
        return bool((self._negative_features @ feature >= self._negative_similarity_threshold).any())


class VerifiedPhoneBackend:
    def __init__(self, backend, verifier: PhoneProposalVerifier, *,
                 context_verifier: PhoneContextVerifier | None = None):
        self._backend, self.verifier = backend, verifier
        self.context_verifier = context_verifier
        self.model_id = backend.model_id + '+proposal-' + verifier.sha256[:12]
        if context_verifier is not None:
            self.model_id += '+context-' + context_verifier.sha256[:12]
            if context_verifier.negative_samples_sha256 is not None:
                self.model_id += '+negatives-' + context_verifier.negative_samples_sha256[:12]
        self.last_latency_ms = 0.0

    @property
    def supports_person_detection(self):
        return self._backend.supports_person_detection

    def reject_phone(self, frame, box):
        if self.verifier.reject(frame, box):
            return True
        return self.context_verifier is not None and self.context_verifier.reject(frame, box)

    def detect(self, bgr_frame, timestamp_ms):
        started = time.perf_counter()
        proposals = self._backend.detect(bgr_frame, timestamp_ms)
        kept = tuple(d for d in proposals
                     if not is_phone_class_name(d.class_name)
                     or not self.reject_phone(bgr_frame, d.box))
        self.last_latency_ms = (time.perf_counter()-started)*1000
        return tuple(replace(d, model_id=self.model_id, latency_ms=self.last_latency_ms) for d in kept)

    def close(self):
        self._backend.close()
