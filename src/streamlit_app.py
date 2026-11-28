from collections import Counter, deque
from os import environ
from pathlib import Path
from threading import Lock
from time import monotonic_ns

import av
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from github_model_state import GitHubModelState
from live_predictor import (
    LABEL_PATTERN,
    SAMPLES_PER_SIGN,
    add_sign,
    create_hand_landmarker,
    extend_model,
    load_or_initialize_model,
    predict_sample,
    track_frame,
)

ASSET_PATH = Path(__file__).resolve().parent.parent / "hand_landmarker.task"
CAPTURE_INTERVAL_MS = 180


class ModelStore:
    def __init__(self):
        self._lock = Lock()
        self._model = None
        self._state = None
        self._storage_error = None
        self.retry_storage()
        if self._model is None:
            self._model = load_or_initialize_model()

    def retry_storage(self):
        with self._lock:
            try:
                state = GitHubModelState.from_environment()
                if state is None and environ.get("SIGN_HOSTED") == "1":
                    raise ValueError("Set SIGN_STATE_REPO and SIGN_STATE_TOKEN in Streamlit Secrets.")
                stored_model = state.load()[0] if state else None
            except (OSError, ValueError) as error:
                self._state = None
                self._storage_error = str(error)
            else:
                self._state = state
                self._storage_error = None
                if stored_model is not None:
                    self._model = stored_model

    def storage_error(self):
        with self._lock:
            return self._storage_error

    def prototypes(self):
        with self._lock:
            return self._model["prototypes"]

    def teach(self, label, samples):
        with self._lock:
            if self._storage_error:
                raise OSError(self._storage_error)
            if self._state is None:
                self._model = add_sign(load_or_initialize_model(), label, samples)
                return

            current, version = self._state.load()
            updated = extend_model(current or self._model, label, samples)
            self._state.save(updated, version)
            self._model = updated


class DemoSession:
    def __init__(self, store):
        self.store = store
        self._lock = Lock()
        self._tracker = None
        self._timestamp_ms = 0
        self._history = deque(maxlen=7)
        self._prediction = None
        self._capture_label = None
        self._samples = []
        self._next_sample_ms = 0

    def process_frame(self, video_frame):
        frame = video_frame.to_ndarray(format="bgr24")
        with self._lock:
            if self._tracker is None:
                self._tracker = create_hand_landmarker(ASSET_PATH)
            self._timestamp_ms = max(monotonic_ns() // 1_000_000, self._timestamp_ms + 1)
            frame, sample = track_frame(frame, self._tracker, self._timestamp_ms)
            if sample is None:
                self._history.clear()
                self._prediction = None
            else:
                label, _ = predict_sample(sample, self.store.prototypes())
                self._history.append(label)
                self._prediction = Counter(self._history).most_common(1)[0][0]
                if (
                    self._capture_label is not None
                    and len(self._samples) < SAMPLES_PER_SIGN
                    and self._timestamp_ms >= self._next_sample_ms
                ):
                    self._samples.append(sample)
                    self._next_sample_ms = self._timestamp_ms + CAPTURE_INTERVAL_MS

        output = av.VideoFrame.from_ndarray(frame, format="bgr24")
        output.pts = video_frame.pts
        output.time_base = video_frame.time_base
        return output

    def stop_stream(self):
        with self._lock:
            tracker, self._tracker = self._tracker, None
            self._history.clear()
            self._prediction = None
            if tracker is not None:
                tracker.close()

    def status(self):
        with self._lock:
            return self._prediction, self._capture_label, len(self._samples)

    def start_capture(self, label):
        if not LABEL_PATTERN.fullmatch(label):
            raise ValueError("Use a letter first, then letters, digits or underscores (24 characters max).")
        if label == "unknown" or label in self.store.prototypes():
            raise ValueError("Choose a label that is not already in the vocabulary.")
        with self._lock:
            self._capture_label = label
            self._samples = []
            self._next_sample_ms = 0

    def cancel_capture(self):
        with self._lock:
            self._capture_label = None
            self._samples = []

    def save_capture(self):
        with self._lock:
            label = self._capture_label
            if label is None or len(self._samples) != SAMPLES_PER_SIGN:
                raise ValueError("Capture all the samples before saving.")
            samples = list(self._samples)
        self.store.teach(label, samples)
        self.cancel_capture()
        with self._lock:
            self._history.clear()
        return label


@st.cache_resource
def get_model_store():
    return ModelStore()


def show_controls(session, playing):
    prediction, label, count = session.status()
    value = prediction.replace("_", " ") if prediction else "Show a gesture"
    st.metric("Prediction", value if playing else "Camera off")

    st.subheader("Add New Sign")
    storage_error = session.store.storage_error()
    if storage_error:
        st.warning(f"Saving new signs is paused. {storage_error}")
        if st.button("Retry storage"):
            session.store.retry_storage()
            st.rerun()
    elif label is None:
        new_label = st.text_input("Sign label", placeholder="e.g. thumb_side", max_chars=24)
        if st.button("Start capture", type="primary", disabled=not playing):
            try:
                session.start_capture(new_label.strip().lower())
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state.pop("saved_sign", None)
                st.rerun()
    else:
        st.progress(count / SAMPLES_PER_SIGN, text=f"{label} - {count}/{SAMPLES_PER_SIGN} samples")
        if count < SAMPLES_PER_SIGN:
            message = "Hold the pose and vary your angle slightly." if playing else "Start the camera to resume."
            st.caption(message)
        save, cancel = st.columns(2)
        if save.button("Save sign", type="primary", disabled=count < SAMPLES_PER_SIGN):
            try:
                st.session_state.saved_sign = session.save_capture()
            except (OSError, ValueError) as error:
                st.error(str(error))
            else:
                st.rerun()
        if cancel.button("Cancel capture"):
            session.cancel_capture()
            st.rerun()

    if "saved_sign" in st.session_state:
        st.success(f"Saved {st.session_state.saved_sign}. Try it in front of the camera.")

    signs = sorted(session.store.prototypes())
    with st.expander(f"Learned signs ({len(signs)})"):
        st.write(", ".join(signs))


def main():
    st.set_page_config(page_title="Sign Vocabulary", layout="wide")
    st.title("Sign Vocabulary")

    if "sign_session" not in st.session_state:
        try:
            st.session_state.sign_session = DemoSession(get_model_store())
        except (OSError, ValueError) as error:
            st.error(f"Could not open the sign model. {error}")
            return
    session = st.session_state.sign_session

    preview, controls = st.columns([1.55, 1], gap="large")
    with preview:
        st.subheader("Live camera")
        camera = webrtc_streamer(
            key="sign-camera",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=None if environ.get("SIGN_HOSTED") == "1" else {"iceServers": []},
            media_stream_constraints={
                "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                "audio": False,
            },
            video_frame_callback=session.process_frame,
            on_video_ended=session.stop_stream,
            async_processing=False,
        )

    playing = camera.state.playing
    with controls:
        st.fragment(show_controls, run_every=0.25 if playing else None)(session, playing)


if __name__ == "__main__":
    main()
