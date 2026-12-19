# Live translation chat

Two people share one Mac and one microphone and speak different languages. Each pane shows the whole conversation in its own language: your own messages as you said or typed them, the other person's as a translation with the original underneath.

## Launch

```sh
make translate
```

from the repository root. It builds and starts the translation server (`make -C hymt serve`) and the speech server (`make -C whisper serve`), waits until both answer `GET /v1/models`, then prints the app URL (default `http://127.0.0.1:11700`). Ctrl-C stops the app and both model servers.

Tests, with fake model servers: `make translate-check`.

## Architecture

- `server.mjs`: one Node process (`node:http` only). Serves `public/`, takes audio and typed text by POST, pushes events to the browser over Server-Sent Events, calls the two model servers over HTTP.
- Browser to server: `POST /api/audio` (raw PCM, signed 16-bit little-endian, mono, 16 kHz, about every 250 ms; `?end=1` when the microphone is switched off), `POST /api/text` `{pane, text}`, `POST /api/config` `{a, b}`.
- Server to browser, `GET /api/events`: `config`, `status`, `partial`, `final`, `translation`, `translation_done`, `discard`, `error`.
- Speech is cut into utterances by an energy gate: start after 90 ms above an adaptive noise floor, end after 600 ms of silence, forced cut at 28 s, less than 300 ms of speech is dropped. Only utterances reach the speech server, about once a second while speech goes on and once at the end, one request at a time.
- An utterance goes to pane A when the detected language is A's, otherwise to pane B, and is translated into the other pane's language.

## Environment

- `PORT` (11700), `HYMT_URL` (`http://127.0.0.1:11604`), `WHISPER_URL` (`http://127.0.0.1:11603`).
- `HYMT_CMD`, `WHISPER_CMD`: commands that start the model servers. Each runs only when its URL does not answer yet, and gets `PORT` set to the port of its URL.
- `VAD_RMS` (150): lowest frame level, on the 16-bit scale, that can count as speech. Raise it when room noise starts utterances.

## Known limits

- One conversation per server, kept only in the open page: a reload clears it.
- With one microphone the speaker is known only by language, so two panes with the same language put all speech in pane A.
- A sudden steady noise louder than three times the noise floor starts an utterance until the floor adapts (the floor grows 0.5 % per 30 ms frame).
- The microphone needs a secure context: open the app on `127.0.0.1` or `localhost`.
- A translation is capped at 256 tokens.
