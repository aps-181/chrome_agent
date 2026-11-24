import asyncio
import base64
import contextlib
import io
import json
import os
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
from elevenlabs import AsyncElevenLabs, CommitStrategy, RealtimeEvents

from voice import VoiceConfig, VoiceError, VoiceSession


class ConfigTests(unittest.TestCase):
    def test_missing_key_and_invalid_silence(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(VoiceError, "ELEVENLABS_API_KEY"):
                VoiceConfig.from_env()
        for value in ("invalid", "0", "4", "nan"):
            with patch.dict(os.environ, {"ELEVENLABS_API_KEY": "private-key",
                                       "VOICE_SILENCE_SECONDS": value}, clear=True):
                with self.assertRaises(VoiceError):
                    VoiceConfig.from_env()

    def test_configurable_models_and_key_not_in_repr(self):
        with patch.dict(os.environ, {
            "ELEVENLABS_API_KEY": "private-key", "ELEVENLABS_VOICE_ID": "voice-id",
            "ELEVENLABS_STT_MODEL": "stt-model", "ELEVENLABS_TTS_MODEL": "tts-model",
            "VOICE_SILENCE_SECONDS": "2",
        }, clear=True):
            config = VoiceConfig.from_env()
        self.assertNotIn("private-key", repr(config))
        self.assertEqual((config.voice_id, config.stt_model, config.tts_model,
                          config.silence_seconds), ("voice-id", "stt-model", "tts-model", 2))


class VoiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.handlers = {}
        self.started = asyncio.Event()
        self.input = Mock()
        self.output = Mock()
        self.pcm = b"\x01\x00" * 1600
        self.connection = SimpleNamespace(
            on=lambda event, handler: self.handlers.update({event: handler}),
            send=AsyncMock(side_effect=self.send), close=AsyncMock())
        self.client = SimpleNamespace(
            speech_to_text=SimpleNamespace(realtime=SimpleNamespace(
                connect=AsyncMock(return_value=self.connection))),
            text_to_speech=SimpleNamespace(stream=Mock(side_effect=self.response)))
        self.audio = SimpleNamespace(
            RawInputStream=Mock(side_effect=self.input_stream),
            RawOutputStream=Mock(return_value=self.output))
        self.voice = VoiceSession(VoiceConfig(api_key="test"),
                                  client=self.client, audio=self.audio)

    def input_stream(self, **kwargs):
        def start():
            self.started.set()
            kwargs["callback"](self.pcm, 1600, None, False)
        self.input.start.side_effect = start
        return self.input

    async def send(self, data):
        self.handlers[RealtimeEvents.COMMITTED_TRANSCRIPT]({"text": ""})
        self.handlers[RealtimeEvents.COMMITTED_TRANSCRIPT]({"text": " Spoken task "})

    async def response(self, **kwargs):
        for chunk in (b"\x01", b"\x00\x02", b"\x00"):
            yield chunk

    async def test_committed_transcript_and_input_cleanup(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(await self.voice.listen(), "Spoken task")
        options = self.client.speech_to_text.realtime.connect.call_args.args[0]
        self.assertEqual(options["commit_strategy"], CommitStrategy.VAD)
        self.assertEqual(options["vad_silence_threshold_secs"], 1.5)
        data = self.connection.send.call_args.args[0]
        self.assertEqual(base64.b64decode(data["audio_base_64"]), self.pcm)
        self.input.close.assert_called_once()
        self.connection.close.assert_awaited_once()
        self.audio.RawOutputStream.assert_not_called()

    async def test_cancellation_closes_microphone_and_connection(self):
        self.connection.send.side_effect = None
        with contextlib.redirect_stdout(io.StringIO()):
            task = asyncio.create_task(self.voice.listen())
            await self.started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.input.close.assert_called_once()
        self.connection.close.assert_awaited_once()

    async def test_server_error_does_not_expose_payload(self):
        async def reject(data):
            self.handlers[RealtimeEvents.ERROR]({"error": "private server payload"})
        self.connection.send.side_effect = reject
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(VoiceError) as caught:
            await self.voice.listen()
        self.assertNotIn("private server payload", str(caught.exception))
        self.input.close.assert_called_once()
        self.connection.close.assert_awaited_once()

    async def test_network_failure_closes_unstarted_input(self):
        self.client.speech_to_text.realtime.connect.side_effect = OSError("offline")
        with self.assertRaises(VoiceError):
            await self.voice.listen()
        self.input.start.assert_not_called()
        self.input.close.assert_called_once()

    async def test_microphone_overflow_does_not_submit_partial_audio(self):
        def input_stream(**kwargs):
            self.input.start.side_effect = lambda: kwargs["callback"](self.pcm, 1600, None, True)
            return self.input
        self.audio.RawInputStream.side_effect = input_stream
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(VoiceError, "overflowed"):
            await self.voice.listen()
        self.connection.send.assert_not_awaited()
        self.input.close.assert_called_once()
        self.connection.close.assert_awaited_once()

    async def test_closed_connection_returns_to_text_instead_of_waiting(self):
        async def disconnect(data):
            self.handlers[RealtimeEvents.CLOSE]({"code": 1006})
        self.connection.send.side_effect = disconnect
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(VoiceError, "closed"):
            await self.voice.listen()
        self.input.close.assert_called_once()

    async def test_timeout_closes_resources(self):
        self.connection.send.side_effect = None
        self.voice.listen_timeout = 0.01
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(VoiceError, "timed out"):
            await self.voice.listen()
        self.input.close.assert_called_once()
        self.connection.close.assert_awaited_once()

    async def test_playback_aligns_pcm_and_drains_before_close(self):
        await self.voice.speak("Hello")
        self.assertEqual([call.args[0] for call in self.output.write.call_args_list],
                         [b"\x01\x00", b"\x02\x00"])
        self.output.stop.assert_called_once()
        self.output.close.assert_called_once()
        self.audio.RawInputStream.assert_not_called()
        self.assertEqual(self.client.text_to_speech.stream.call_args.kwargs["text"], "Hello")

    async def test_real_sdk_stream_contract_without_network(self):
        requests = []
        def respond(request):
            requests.append(request)
            return httpx.Response(200, content=self.pcm, headers={"content-type": "audio/pcm"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            self.voice.client = AsyncElevenLabs(api_key="test", httpx_client=http_client)
            await self.voice.speak("Hello")
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].url.path,
                         "/v1/text-to-speech/JBFqnCBsd6RMkjVDRZzb/stream")
        self.assertEqual(requests[0].url.params["output_format"], "pcm_16000")
        self.assertEqual(json.loads(requests[0].content)["model_id"], "eleven_flash_v2_5")
        self.assertEqual(b"".join(call.args[0] for call in self.output.write.call_args_list), self.pcm)
        self.output.stop.assert_called_once()
        self.output.close.assert_called_once()

    async def test_empty_audio_and_playback_error(self):
        async def empty(**kwargs):
            if False:
                yield b""
        self.client.text_to_speech.stream.side_effect = empty
        with self.assertRaisesRegex(VoiceError, "no speech audio"):
            await self.voice.speak("Hello")
        self.client.text_to_speech.stream.side_effect = self.response
        self.output.write.side_effect = OSError("device offline")
        with self.assertRaisesRegex(VoiceError, "Speech playback failed"):
            await self.voice.speak("Hello")
        self.output.close.assert_called_once()

    async def test_cancellation_aborts_and_joins_playback(self):
        started = asyncio.Event()
        released = threading.Event()
        loop = asyncio.get_running_loop()
        def write(data):
            loop.call_soon_threadsafe(started.set)
            released.wait(timeout=2)
        self.output.write.side_effect = write
        self.output.abort.side_effect = released.set
        task = asyncio.create_task(self.voice.speak("Hello"))
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(released.is_set())
        self.output.close.assert_called_once()

    async def test_owned_http_client_closes(self):
        self.voice._http_client = SimpleNamespace(aclose=AsyncMock())
        await self.voice.aclose()
        self.voice._http_client.aclose.assert_awaited_once()
        self.assertFalse(self.voice.listening_enabled)
        self.assertFalse(self.voice.speaking_enabled)


if __name__ == "__main__":
    unittest.main()