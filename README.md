# calls-ai-summary

Запис дзвінка → транскрипт з таймкодами → summary за твоїм промптом.
Мови: українська, польська, англійська, у будь-якій комбінації.

## Установка (Mac)

Потрібні Python 3.10 або новіший і [Claude Code](https://code.claude.com/docs/en/setup).

```bash
git clone https://github.com/luckynick/calls-ai-summary.git && cd calls-ai-summary
brew install ffmpeg
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
claude auth login      # один раз, вибери свій акаунт claude.ai
```

Summary завжди йде через твою підписку Claude і витрачає її ліміти. API-ключ не потрібен:
навіть якщо `ANTHROPIC_API_KEY` є в системі, скрипт його не використає.
Модель за замовчуванням Sonnet. Інша: рядок `llm_model: opus` у `call.yaml`.

Підписка не вміє розпізнавати аудіо, це робить Whisper на твоєму комп'ютері (безкоштовно).
Лише для `asr: elevenlabs` потрібен окремий ключ: `export ELEVENLABS_API_KEY=...`

## Запуск

1. Скопіюй `calls/example` у нову папку, поклади туди запис і поправ `call.yaml`.
2. Запусти:

```bash
python callnotes.py transcribe calls/demo
python callnotes.py summarize  calls/demo
python callnotes.py summarize  calls/demo --prompt status --lang pl
```

`transcribe` потрібен один раз на дзвінок. `summarize` можна повторювати з різними промптами і мовами:
кожен варіант лягає в окремий файл, наприклад `summary-status-pl.md`.

При першому запуску `asr: local` завантажить модель Whisper (приблизно 1.6 ГБ).

## Як записати дві доріжки в OBS

1. Додай джерела: мікрофон і macOS Audio Capture (системний звук).
2. Edit → Advanced Audio Properties: мікрофону залиш тільки Track 1, системному звуку тільки Track 2.
3. Settings → Output → Advanced → Recording: познач Audio Track 1 і 2, формат mkv.
4. Говори в навушниках. Без них мікрофон чує клієнта, і транскрипт виходить брудний.

У `call.yaml` Track 1 це `stream: 0`, Track 2 це `stream: 1`.

## Свій промпт

Поклади файл у `prompts/`, наприклад `prompts/hr.md`, і запусти з `--prompt hr`.
Пиши звичайними словами, що саме потрібно і в якій структурі. Про таймкоди дбати не треба:
модель посилається на номери реплік, а час підставляє скрипт.

## Що варто знати

- Папка `calls/` закрита в `.gitignore` (крім прикладу), тому записи і транскрипти не потраплять у git.
- `asr: local` вважає, що на одній доріжці одна людина і одна мова. Кілька людей на доріжці: `asr: elevenlabs` і `diarize: true`.
- Явна мова (`language: uk`) надійніша за `auto`.
- З `asr: local` аудіо не покидає комп'ютер, але текст транскрипту йде в Claude.
- Скрипт попереджає, якщо модель послалась на неіснуючу репліку, сама написала час або на доріжках чути луну.
