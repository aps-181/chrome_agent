"""Turn-based ElevenLabs speech with in-memory PCM audio."""

import asyncio
import base64
import os
from contextlib import aclosing, suppress
from dataclasses import dataclass, field


class VoiceError(RuntimeError):
    pass


@dataclass(frozen=True)
class VoiceConfig:
    api_key: str = field(repr=False)
    voice_id: str = "JBFqnCBsd6RMkjVDRZzb"
    stt_model: str = "scribe_v2_realtime"
    tts_model: str = "eleven_flash_v2_5"
    silence_seconds: float = 1.5

    def __post_init__(self):
        if not self.api_key.strip():
            raise VoiceError("Set ELEVENLABS_API_KEY to enable voice.")
        if not all((self.voice_id, self.stt_model, self.tts_model)):
            raise VoiceError("ElevenLabs voice and model IDs must not be empty.")
        if not 0.3 <= self.silence_seconds <= 3.0:
            raise VoiceError("VOICE_SILENCE_SECONDS must be between 0.3 and 3.0.")

    @classmethod
    def from_env(cls):
        try:
            silence = float(os.getenv("VOICE_SILENCE_SECONDS", "1.5"))
        except ValueError:
            raise VoiceError("VOICE_SILENCE_SECONDS must be a number.") from None
        return cls(
            api_key=os.getenv("ELEVENLABS_API_KEY", "").strip(),
            voice_id=os.getenv("ELEVENLABS_VOICE_ID", cls.voice_id).strip(),
            stt_model=os.getenv("ELEVENLABS_STT_MODEL", cls.stt_model).strip(),
            tts_model=os.getenv("ELEVENLABS_TTS_MODEL", cls.tts_model).strip(),
            silence_seconds=silence,
        )


class VoiceSession:
    sample_rate = 16000
    listen_timeout = 60.0

    def __init__(self, config: VoiceConfig, *, client=None, audio=None):
        self.config = config
        self.listening_enabled = True
        self.speaking_enabled = True
        self._http_client = None
        try:
            if audio is None:
                import sounddevice as audio
            if client is None:
                import httpx
                from elevenlabs import AsyncElevenLabs
                self._http_client = httpx.AsyncClient(timeout=20.0)
                client = AsyncElevenLabs(api_key=config.api_key,
                                         httpx_client=self._http_client, timeout=20.0)
        except (ImportError, OSError):
            raise VoiceError("Install voice dependencies from requirements.txt; "
                             "PortAudio must be available.") from None
        self.client = client
        self.audio = audio

    async def listen(self) -> str:
        from elevenlabs import AudioFormat, CommitStrategy, RealtimeAudioOptions, RealtimeEvents

        loop = asyncio.get_running_loop()
        transcript = loop.create_future()
        chunks = asyncio.Queue(maxsize=20)
        stream = connection = sender = None

        def fail(message):
            if not transcript.done():
                transcript.set_exception(VoiceError(message))

        def committed(data):
            text = data.get("text", "").strip()
            if text and not transcript.done():
                transcript.set_result(text)

        def enqueue(chunk, failed):
            if transcript.done():
                return
            if failed or chunks.full():
                fail("Microphone audio overflowed. Check your input device or connection.")
            else:
                chunks.put_nowait(chunk)

        def capture(data, frames, timing, status):
            loop.call_soon_threadsafe(enqueue, bytes(data), bool(status))

        async def send_audio():
            try:
                while not transcript.done():
                    chunk = await chunks.get()
                    await asyncio.wait_for(connection.send({
                        "audio_base_64": base64.b64encode(chunk).decode("ascii"),
                        "sample_rate": self.sample_rate,
                    }), timeout=10.0)
            except Exception:
                fail("Audio upload failed. Check your network and ElevenLabs access.")

        try:
            stream = self.audio.RawInputStream(
                samplerate=self.sample_rate, channels=1, dtype="int16",
                blocksize=1600, callback=capture)
            connection = await asyncio.wait_for(
                self.client.speech_to_text.realtime.connect(RealtimeAudioOptions(
                    model_id=self.config.stt_model, audio_format=AudioFormat.PCM_16000,
                    sample_rate=self.sample_rate, commit_strategy=CommitStrategy.VAD,
                    vad_silence_threshold_secs=self.config.silence_seconds,
                    min_speech_duration_ms=100, min_silence_duration_ms=100,
                )), timeout=20.0)
            connection.on(RealtimeEvents.COMMITTED_TRANSCRIPT, committed)
            connection.on(RealtimeEvents.ERROR, lambda data: fail(
                "Transcription failed. Check your API key, model, quota and network."))
            connection.on(RealtimeEvents.CLOSE, lambda data=None: fail(
                "The transcription connection closed. Continue by typing."))
            stream.start()
            print("\nListening... speak or type your task.", flush=True)
            sender = asyncio.create_task(send_audio())
            return await asyncio.wait_for(transcript, timeout=self.listen_timeout)
        except asyncio.TimeoutError:
            raise VoiceError("Listening timed out; the microphone is now paused.") from None
        except VoiceError:
            raise
        except Exception:
            raise VoiceError("Voice input failed. Check microphone permissions, "
                             "your input device and ElevenLabs access.") from None
        finally:
            if not transcript.done():
                transcript.cancel()
            elif not transcript.cancelled():
                transcript.exception()
            if sender:
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)
            if stream:
                with suppress(Exception):
                    stream.close()
            if connection:
                with suppress(Exception):
                    await asyncio.wait_for(connection.close(), timeout=5.0)

    async def _audio_operation(self, stream, operation, *args):
        task = asyncio.create_task(asyncio.to_thread(operation, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            with suppress(Exception):
                stream.abort()
            await asyncio.gather(task, return_exceptions=True)
            raise

    async def speak(self, text: str):
        if not text.strip() or not self.speaking_enabled:
            return
        stream = None
        pending = b""
        try:
            response = self.client.text_to_speech.stream(
                voice_id=self.config.voice_id, model_id=self.config.tts_model,
                text=text, output_format="pcm_16000",
                request_options={"timeout_in_seconds": 20, "max_retries": 0})
            async with aclosing(response):
                async for chunk in response:
                    pending += chunk
                    aligned_length = len(pending) - len(pending) % 2
                    if not aligned_length:
                        continue
                    if stream is None:
                        stream = self.audio.RawOutputStream(
                            samplerate=self.sample_rate, channels=1, dtype="int16")
                        stream.start()
                    await self._audio_operation(stream, stream.write, pending[:aligned_length])
                    pending = pending[aligned_length:]
            if pending:
                raise VoiceError("ElevenLabs returned incomplete PCM audio.")
            if stream is None:
                raise VoiceError("ElevenLabs returned no speech audio.")
            await self._audio_operation(stream, stream.stop)
        except VoiceError:
            raise
        except Exception:
            raise VoiceError("Speech playback failed. Check your output device, "
                             "API key, voice ID and ElevenLabs quota.") from None
        finally:
            if stream:
                with suppress(Exception):
                    stream.abort()
                with suppress(Exception):
                    stream.close()

    async def aclose(self):
        self.listening_enabled = False
        self.speaking_enabled = False
        if self._http_client:
            await self._http_client.aclose()