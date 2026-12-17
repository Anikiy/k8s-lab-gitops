"""mp3/wav/flac/ogg bytes -> mono FP32 @ 16 kHz + служебные тензоры для dual-модели GigaAM.

Эмитит START=True, END=True, STREAMING=False, чтобы dual_backend (mode=cached)
уходил в one-pass полный контекст (_one_pass) и распознавал целый клип за запрос.
"""

import io

import numpy as np
import soundfile as sf
import torch
import torchaudio
import triton_python_backend_utils as pb_utils

TARGET_SR = 16000


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                raw = (
                    pb_utils.get_input_tensor_by_name(request, "audio_bytes")
                    .as_numpy()
                    .tobytes()
                )
                # soundfile 0.13 (libsndfile >= 1.1) декодирует mp3 нативно, ffmpeg не нужен
                wave, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
                wave = wave.mean(axis=1)  # к моно
                if sr != TARGET_SR:
                    wave = torchaudio.functional.resample(
                        torch.from_numpy(wave)[None], sr, TARGET_SR
                    )[0].numpy()
                wave = np.ascontiguousarray(wave, dtype=np.float32)

                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[
                            pb_utils.Tensor("AUDIO", wave),
                            pb_utils.Tensor(
                                "AUDIO_LENGTH",
                                np.array([wave.shape[0]], dtype=np.int64),
                            ),
                            pb_utils.Tensor(
                                "STREAM_ID", np.array([b"clip"], dtype=object)
                            ),
                            pb_utils.Tensor("START", np.array([True])),
                            pb_utils.Tensor("END", np.array([True])),
                            pb_utils.Tensor("STREAMING", np.array([False])),
                        ]
                    )
                )
            except Exception as error:  # noqa: BLE001 — отдаём ошибку клиенту
                responses.append(
                    pb_utils.InferenceResponse(
                        error=pb_utils.TritonError(f"mp3_decoder: {error}")
                    )
                )
        return responses 