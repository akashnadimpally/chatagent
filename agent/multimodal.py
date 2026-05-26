"""
Multimodal processing module for Azure AI Foundry.

Provides functions for:
- Image-to-Text (Azure GPT-4o Vision)
- Video-to-Text (OpenCV frame extraction + Vision)
- Speech-to-Text (Azure Speech SDK)
- Live Interactive (Continuous recognition with silence detection)
"""

import os
import io
import base64
import tempfile
import logging
from typing import Optional, Callable, List, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Image-to-Text
# ---------------------------------------------------------------------------

def analyze_image(
    image_bytes: bytes,
    prompt: str = "Describe this image in detail.",
    mime_type: str = "image/jpeg",
) -> str:
    """
    Analyze an image using Azure AI Foundry's GPT-4o Vision capability.

    Encodes the image as base64 and sends it via the OpenAI-compatible
    chat completions endpoint.

    Args:
        image_bytes: Raw bytes of the image file.
        prompt: The user prompt to accompany the image.
        mime_type: MIME type of the image (e.g. image/jpeg, image/png).

    Returns:
        The model's text description of the image.
    """
    from openai import OpenAI

    api_key = os.getenv("AZURE_FOUNDRY_API_KEY")
    endpoint = os.getenv("AZURE_FOUNDRY_ENDPOINT")
    vision_model = os.getenv("AZURE_FOUNDRY_VISION_MODEL", "gpt-4o")

    if not api_key or not endpoint:
        raise ValueError(
            "AZURE_FOUNDRY_API_KEY and AZURE_FOUNDRY_ENDPOINT must be set "
            "in .env to use image analysis."
        )

    # Check if this is a standard Azure OpenAI endpoint (has api_version)
    api_version = os.getenv("AZURE_FOUNDRY_API_VERSION")

    if api_version:
        from openai import AzureOpenAI
        client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=api_version,
        )
    else:
        client = OpenAI(
            api_key=api_key,
            base_url=endpoint,
        )

    # Encode image to base64 data URI
    b64_image = base64.b64encode(image_bytes).decode("utf-8")
    data_uri = f"data:{mime_type};base64,{b64_image}"

    response = client.chat.completions.create(
        model=vision_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": data_uri},
                    },
                ],
            }
        ],
        max_tokens=1024,
    )

    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Video-to-Text
# ---------------------------------------------------------------------------

def _extract_frames(
    video_bytes: bytes,
    interval_seconds: float = 2.0,
    max_frames: int = 20,
) -> List[Tuple[float, bytes]]:
    """
    Extract key frames from a video at a fixed interval.

    Args:
        video_bytes: Raw bytes of the video file.
        interval_seconds: Seconds between each extracted frame.
        max_frames: Maximum number of frames to extract.

    Returns:
        List of (timestamp_seconds, jpeg_bytes) tuples.
    """
    import cv2
    import numpy as np

    # Write video bytes to a temporary file (OpenCV needs a file path)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    frames: List[Tuple[float, bytes]] = []

    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise RuntimeError("Failed to open video file with OpenCV.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps
        frame_interval = int(fps * interval_seconds)

        frame_idx = 0
        while cap.isOpened() and len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                timestamp = frame_idx / fps
                # Encode frame as JPEG bytes
                success, buffer = cv2.imencode(".jpg", frame)
                if success:
                    frames.append((timestamp, buffer.tobytes()))

            frame_idx += 1

        cap.release()
    finally:
        os.unlink(tmp_path)

    return frames


def analyze_video(
    video_bytes: bytes,
    prompt: str = "Describe what happens in this video.",
    interval_seconds: float = 2.0,
    max_frames: int = 20,
) -> dict:
    """
    Analyze a video by extracting frames and sending them to Azure GPT-4o Vision.

    Flow:
    1. Extract frames from video at regular intervals
    2. Analyze each frame with the vision model
    3. Summarize all frame descriptions into a coherent narrative

    Args:
        video_bytes: Raw bytes of the video file.
        prompt: The user prompt for the video analysis.
        interval_seconds: Seconds between each extracted frame.
        max_frames: Maximum number of frames to extract.

    Returns:
        Dict with keys:
        - "summary": coherent narrative of the video
        - "frame_descriptions": list of per-frame descriptions
        - "frame_count": number of frames analyzed
        - "frame_images": list of base64-encoded JPEG thumbnail strings
    """
    from openai import OpenAI

    api_key = os.getenv("AZURE_FOUNDRY_API_KEY")
    endpoint = os.getenv("AZURE_FOUNDRY_ENDPOINT")
    vision_model = os.getenv("AZURE_FOUNDRY_VISION_MODEL", "gpt-4o")

    if not api_key or not endpoint:
        raise ValueError(
            "AZURE_FOUNDRY_API_KEY and AZURE_FOUNDRY_ENDPOINT must be set "
            "in .env to use video analysis."
        )

    api_version = os.getenv("AZURE_FOUNDRY_API_VERSION")

    if api_version:
        from openai import AzureOpenAI
        client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=api_version,
        )
    else:
        client = OpenAI(
            api_key=api_key,
            base_url=endpoint,
        )

    # Step 1: Extract frames
    frames = _extract_frames(video_bytes, interval_seconds, max_frames)
    if not frames:
        raise RuntimeError("No frames could be extracted from the video.")

    # Step 2: Analyze each frame
    frame_descriptions = []
    frame_thumbnails = []

    for idx, (timestamp, jpeg_bytes) in enumerate(frames):
        b64_img = base64.b64encode(jpeg_bytes).decode("utf-8")
        frame_thumbnails.append(b64_img)
        data_uri = f"data:image/jpeg;base64,{b64_img}"

        try:
            response = client.chat.completions.create(
                model=vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"This is frame {idx + 1} at {timestamp:.1f}s from a video. "
                                        f"Briefly describe what you see in 1-2 sentences.",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": data_uri},
                            },
                        ],
                    }
                ],
                max_tokens=200,
            )
            desc = response.choices[0].message.content
            frame_descriptions.append(f"[{timestamp:.1f}s] {desc}")
        except Exception as e:
            frame_descriptions.append(f"[{timestamp:.1f}s] (Error analyzing frame: {e})")
            logger.warning(f"Failed to analyze frame at {timestamp:.1f}s: {e}")

    # Step 3: Summarize all descriptions into a coherent narrative
    all_descriptions = "\n".join(frame_descriptions)
    summary_prompt = (
        f"The following are frame-by-frame descriptions extracted from a video. "
        f"The user's request is: \"{prompt}\"\n\n"
        f"Frame descriptions:\n{all_descriptions}\n\n"
        f"Based on these frame descriptions, provide a coherent, detailed summary "
        f"of what happens in the video. Be descriptive but concise."
    )

    summary_response = client.chat.completions.create(
        model=vision_model,
        messages=[{"role": "user", "content": summary_prompt}],
        max_tokens=800,
    )
    summary = summary_response.choices[0].message.content

    return {
        "summary": summary,
        "frame_descriptions": frame_descriptions,
        "frame_count": len(frames),
        "frame_images": frame_thumbnails,
    }


# ---------------------------------------------------------------------------
# Speech-to-Text (File-based)
# ---------------------------------------------------------------------------

def transcribe_audio(
    audio_bytes: bytes,
    audio_format: str = "wav",
) -> str:
    """
    Transcribe audio using Azure Speech Service.

    Args:
        audio_bytes: Raw bytes of the audio file.
        audio_format: Format of the audio (wav, mp3, flac, ogg).

    Returns:
        The transcribed text.
    """
    import azure.cognitiveservices.speech as speechsdk

    speech_key = os.getenv("AZURE_SPEECH_KEY")
    speech_region = os.getenv("AZURE_SPEECH_REGION")

    if not speech_key or not speech_region:
        raise ValueError(
            "AZURE_SPEECH_KEY and AZURE_SPEECH_REGION must be set in .env "
            "to use speech-to-text."
        )

    speech_config = speechsdk.SpeechConfig(
        subscription=speech_key,
        region=speech_region,
    )
    # Enable automatic language detection or set to English by default
    speech_config.speech_recognition_language = "en-US"

    # Write audio to temp file for the SDK
    suffix_map = {
        "wav": ".wav",
        "mp3": ".mp3",
        "flac": ".flac",
        "ogg": ".ogg",
        "webm": ".webm",
        "m4a": ".m4a",
    }
    suffix = suffix_map.get(audio_format.lower(), ".wav")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        audio_config = speechsdk.audio.AudioConfig(filename=tmp_path)
        recognizer = speechsdk.SpeechRecognizer(
            speech_config=speech_config,
            audio_config=audio_config,
        )

        # Use continuous recognition for longer files
        all_results = []
        done = False

        def on_recognized(evt):
            if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
                all_results.append(evt.result.text)

        def on_session_stopped(evt):
            nonlocal done
            done = True

        def on_canceled(evt):
            nonlocal done
            if evt.result.reason == speechsdk.ResultReason.Canceled:
                cancellation = evt.result.cancellation_details
                logger.warning(f"Speech recognition canceled: {cancellation.reason}")
                if cancellation.error_details:
                    logger.error(f"Error details: {cancellation.error_details}")
            done = True

        recognizer.recognized.connect(on_recognized)
        recognizer.session_stopped.connect(on_session_stopped)
        recognizer.canceled.connect(on_canceled)

        recognizer.start_continuous_recognition()

        # Wait for recognition to complete
        import time
        timeout = 120  # 2-minute max timeout
        start_time = time.time()
        while not done and (time.time() - start_time) < timeout:
            time.sleep(0.2)

        recognizer.stop_continuous_recognition()

        if not all_results:
            return "(No speech detected in the audio.)"

        return " ".join(all_results)

    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Live Interactive — Continuous Recognition with Silence Detection
# ---------------------------------------------------------------------------

def create_live_recognizer(
    on_recognized: Callable[[str], None],
    on_partial: Optional[Callable[[str], None]] = None,
    silence_timeout_ms: int = 5000,
) -> "speechsdk.SpeechRecognizer":
    """
    Create a continuous speech recognizer configured with a silence timeout.

    When the user pauses for `silence_timeout_ms` milliseconds, the recognized
    text is finalized and the `on_recognized` callback is triggered.

    Args:
        on_recognized: Callback invoked with the final recognized text.
        on_partial: Optional callback for partial/intermediate results.
        silence_timeout_ms: Milliseconds of silence before finalizing (default 5000).

    Returns:
        A configured SpeechRecognizer instance (not yet started).
        Call .start_continuous_recognition() to begin.
    """
    import azure.cognitiveservices.speech as speechsdk

    speech_key = os.getenv("AZURE_SPEECH_KEY")
    speech_region = os.getenv("AZURE_SPEECH_REGION")

    if not speech_key or not speech_region:
        raise ValueError(
            "AZURE_SPEECH_KEY and AZURE_SPEECH_REGION must be set in .env "
            "to use live interactive mode."
        )

    speech_config = speechsdk.SpeechConfig(
        subscription=speech_key,
        region=speech_region,
    )
    speech_config.speech_recognition_language = "en-US"

    # Configure the silence timeout — this controls how long the service
    # waits for silence between phrases before finalizing a result
    speech_config.set_property(
        speechsdk.PropertyId.Speech_SegmentationSilenceTimeoutMs,
        str(silence_timeout_ms),
    )

    # Use default microphone
    audio_config = speechsdk.audio.AudioConfig(use_default_microphone=True)

    recognizer = speechsdk.SpeechRecognizer(
        speech_config=speech_config,
        audio_config=audio_config,
    )

    # Wire up callbacks
    def _on_recognized(evt):
        if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
            text = evt.result.text.strip()
            if text:
                on_recognized(text)

    def _on_recognizing(evt):
        if on_partial and evt.result.text.strip():
            on_partial(evt.result.text.strip())

    recognizer.recognized.connect(_on_recognized)
    recognizer.recognizing.connect(_on_recognizing)

    return recognizer


# ---------------------------------------------------------------------------
# Utility: Push audio frames from streamlit-webrtc to Azure Speech SDK
# ---------------------------------------------------------------------------

class WebRTCAudioProcessor:
    """
    Bridge between streamlit-webrtc audio frames and Azure Speech SDK.

    Collects audio frames from WebRTC, writes them to a push stream
    that feeds into Azure's continuous speech recognizer.
    """

    def __init__(
        self,
        on_recognized: Callable[[str], None],
        on_partial: Optional[Callable[[str], None]] = None,
        silence_timeout_ms: int = 5000,
    ):
        import azure.cognitiveservices.speech as speechsdk

        speech_key = os.getenv("AZURE_SPEECH_KEY")
        speech_region = os.getenv("AZURE_SPEECH_REGION")

        if not speech_key or not speech_region:
            raise ValueError(
                "AZURE_SPEECH_KEY and AZURE_SPEECH_REGION must be set."
            )

        self.on_recognized_callback = on_recognized
        self.on_partial_callback = on_partial

        speech_config = speechsdk.SpeechConfig(
            subscription=speech_key,
            region=speech_region,
        )
        speech_config.speech_recognition_language = "en-US"
        speech_config.set_property(
            speechsdk.PropertyId.Speech_SegmentationSilenceTimeoutMs,
            str(silence_timeout_ms),
        )

        # Create a push stream for feeding audio data
        self.push_stream = speechsdk.audio.PushAudioInputStream(
            stream_format=speechsdk.audio.AudioStreamFormat(
                samples_per_second=16000,
                bits_per_sample=16,
                channels=1,
            )
        )
        audio_config = speechsdk.audio.AudioConfig(stream=self.push_stream)

        self.recognizer = speechsdk.SpeechRecognizer(
            speech_config=speech_config,
            audio_config=audio_config,
        )

        # Wire callbacks
        self.recognizer.recognized.connect(self._handle_recognized)
        self.recognizer.recognizing.connect(self._handle_recognizing)

        self._started = False

    def _handle_recognized(self, evt):
        import azure.cognitiveservices.speech as speechsdk
        if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
            text = evt.result.text.strip()
            if text:
                self.on_recognized_callback(text)

    def _handle_recognizing(self, evt):
        if self.on_partial_callback:
            text = evt.result.text.strip()
            if text:
                self.on_partial_callback(text)

    def start(self):
        """Start continuous recognition."""
        if not self._started:
            self.recognizer.start_continuous_recognition()
            self._started = True

    def stop(self):
        """Stop continuous recognition and close the push stream."""
        if self._started:
            self.recognizer.stop_continuous_recognition()
            self.push_stream.close()
            self._started = False

    def push_audio(self, audio_data: bytes):
        """
        Push raw PCM audio data (16kHz, 16-bit, mono) into the recognizer.

        Args:
            audio_data: Raw PCM audio bytes.
        """
        if self._started:
            self.push_stream.write(audio_data)
