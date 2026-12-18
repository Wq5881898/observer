"""Locally trained verification of phone proposals and clipped screen-edge objects."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

from observer.models import sha256_file
from observer.object_detection import is_phone_class_name


def _load_svm(path: Path):
    import cv2

    if str(path).isascii():
        return cv2.ml.SVM_load(str(path))
    # OpenCV's Windows filename reader can reject Unicode paths. Let Python
    # open the verified file and give the same XML to OpenCV in memory.
    storage = cv2.FileStorage(path.read_text(encoding='utf-8'),
                              cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    try:
        svm = cv2.ml.SVM_create()
        svm.read(storage.getFirstTopLevelNode())
        return svm
    finally:
        storage.release()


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
        self._svm = _load_svm(path)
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


def phone_appearance(frame, box):
    """Describe the proposal and its surroundings without absolute screen coordinates."""
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    x, y = box.x * width, box.y * height
    w, h = box.width * width, box.height * height
    if min(w, h) < 1:
        return None
    features = []
    for pad in (0.04, 0.8):
        left = max(0, round(x - pad * w))
        top = max(0, round(y - pad * h))
        right = min(width, round(x + (1 + pad) * w))
        bottom = min(height, round(y + (1 + pad) * h))
        crop = frame[top:bottom, left:right]
        if not crop.size:
            return None
        patch = cv2.resize(crop, (40, 40), interpolation=cv2.INTER_AREA)
        color = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        gray = color[:, :, 0]
        # Pool colour and contrast in a coarse grid so small shifts are tolerated.
        grid = color.reshape(4, 10, 4, 10, 3)
        palette = grid.mean(axis=(1, 3))
        centers = np.array([128, 128, 128], dtype=np.float32)
        scale = np.array([80, 22, 22], dtype=np.float32)
        features.append(((palette - centers) / scale).ravel())
        features.append((grid.std(axis=(1, 3)) / scale * 2).ravel())
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        magnitude, angle = cv2.cartToPolar(dx, dy, angleInDegrees=True)
        bins = np.floor((angle + 15) / 30).astype(np.int32) % 6
        cells = np.arange(40) // 10
        index = (cells[:, None] * 4 + cells) * 6 + bins
        hist = np.bincount(index.ravel(), weights=magnitude.ravel(), minlength=96)
        hist = hist.reshape(16, 6)
        features.append((hist / (hist.sum(axis=1, keepdims=True) + 1000) * 3).ravel())
    return np.concatenate(features).astype(np.float32)


class PhoneAppearanceVerifier:
    """Colour and texture classifier for both full and clipped phone proposals."""

    proposal_floor = .01
    standard_score = .25
    edge_margin = .005
    small_edge_margin = .02
    feature_count = 384

    def __init__(self, path: Path, expected_sha256: str):
        import cv2

        if sha256_file(path).lower() != expected_sha256.lower():
            raise ValueError('手机彩色复核模型校验失败，未打开摄像头')
        self.sha256 = expected_sha256.lower()
        self._svm = _load_svm(path)
        if (not self._svm.isTrained() or self._svm.getVarCount() != self.feature_count
                or self._svm.getType() != cv2.ml.SVM_C_SVC):
            raise ValueError('手机彩色复核模型格式不匹配，未打开摄像头')

    @staticmethod
    def edge_distance(box):
        return min(box.x, box.y, 1 - box.x - box.width, 1 - box.y - box.height)

    def accepts(self, frame, detection, *, previously_accepted: bool) -> bool:
        import cv2

        box = detection.box
        score = detection.confidence
        standard = score >= self.standard_score and previously_accepted
        clipped = False
        if not standard:
            distance = self.edge_distance(box)
            at_boundary = distance <= self.edge_margin
            clipped = at_boundary and score >= .10
            # A proposal cut off by the sensor can cover more of the frame
            # than a weak, fully visible object near the edge.
            small = (previously_accepted and distance <= self.small_edge_margin
                     and box.width * box.height <= (.03 if at_boundary else .025))
            if score < self.proposal_floor or not (clipped or small):
                return False

        feature = phone_appearance(frame, box)
        if feature is None:
            return standard
        _, raw = self._svm.predict(feature.reshape(1, -1), flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
        # With the pinned -1 / +1 class ordering, negative raw output favours phone.
        margin = -float(raw[0, 0])
        if standard:
            # A large, strong detection already passed both legacy checks.
            # Require clear negative evidence before breaking that track.
            if score >= .90 and box.width * box.height >= .02:
                return margin >= -.50
            return margin >= 0
        # A weak or previously vetoed edge proposal needs stronger colour evidence.
        if clipped:
            return margin >= (.55 if previously_accepted else .60)
        return margin >= (1.0 if score < .04 else .60)


class VerifiedPhoneBackend:
    def __init__(self, backend, verifier: PhoneProposalVerifier, *,
                 context_verifier: PhoneContextVerifier | None = None,
                 appearance_verifier: PhoneAppearanceVerifier | None = None):
        self._backend, self.verifier = backend, verifier
        self.context_verifier = context_verifier
        self.appearance_verifier = appearance_verifier
        self.model_id = backend.model_id + '+proposal-' + verifier.sha256[:12]
        if context_verifier is not None:
            self.model_id += '+context-' + context_verifier.sha256[:12]
            if context_verifier.negative_samples_sha256 is not None:
                self.model_id += '+negatives-' + context_verifier.negative_samples_sha256[:12]
        if appearance_verifier is not None:
            self.model_id += '+appearance-' + appearance_verifier.sha256[:12]
        self.last_latency_ms = 0.0

    @property
    def supports_person_detection(self):
        return self._backend.supports_person_detection

    def reject_phone(self, frame, box):
        if self.verifier.reject(frame, box):
            return True
        return self.context_verifier is not None and self.context_verifier.reject(frame, box)

    def accepts(self, frame, detection):
        if not is_phone_class_name(detection.class_name):
            return True
        appearance = self.appearance_verifier
        if (appearance is not None and detection.confidence < appearance.standard_score
                and appearance.edge_distance(detection.box) > appearance.small_edge_margin):
            return False
        accepted = not self.reject_phone(frame, detection.box)
        if appearance is None:
            return accepted
        return appearance.accepts(frame, detection, previously_accepted=accepted)

    def detect(self, bgr_frame, timestamp_ms):
        started = time.perf_counter()
        proposals = self._backend.detect(bgr_frame, timestamp_ms)
        kept = tuple(d for d in proposals if self.accepts(bgr_frame, d))
        self.last_latency_ms = (time.perf_counter()-started)*1000
        return tuple(replace(d, model_id=self.model_id, latency_ms=self.last_latency_ms) for d in kept)

    def close(self):
        self._backend.close()
