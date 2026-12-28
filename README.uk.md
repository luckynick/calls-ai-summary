# calls-ai-summary

Запис дзвінка з будь-якої платформи → транскрипт з таймкодами → summary за твоїм промптом.

[English](README.md) | **Українська**

- **Твій промпт, твоя структура.** Промпт це звичайний Markdown-файл. У комплекті є sales, discovery і status.
- **Таймкоди, які можна перевірити.** Модель посилається на репліки, а час підставляє скрипт, тому вона його не вигадує.
- **Близько 100 мов,** і кожна сторона дзвінка може говорити своєю. Мова summary задається окремо.
- **Транскрипція на твоєму комп'ютері.** Whisper працює локально, тому за замовчуванням аудіо нікуди не йде.
- **Без API-ключа.** Summary робить [Claude Code](https://code.claude.com/docs/en/setup) через твою підписку Claude.

## Установка

Потрібні Python 3.10 або новіший, ffmpeg і [Claude Code](https://code.claude.com/docs/en/setup) з підпискою Claude. На Mac:

```bash
brew install ffmpeg pipx
pipx install git+https://github.com/luckynick/calls-ai-summary.git
claude auth login      # один раз, вибери свій акаунт claude.ai
```

Або з коду:

```bash
git clone https://github.com/luckynick/calls-ai-summary.git
cd calls-ai-summary
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Запуск

1. Створи папку для дзвінка, наприклад `calls/demo`, і поклади туди запис.
2. Додай поруч `call.yaml`:

   ```yaml
   language: uk            # або de, es, en..., або auto
   summary_language: uk
   prompt: sales
   tracks:
     - {file: call.mkv, stream: 0, speaker: Я}
     - {file: call.mkv, stream: 1, speaker: Клієнт, language: es}
   ```

3. Запусти:

   ```bash
   callnotes transcribe calls/demo
   callnotes summarize  calls/demo
   callnotes summarize  calls/demo --prompt status --lang es
   ```

`transcribe` потрібен один раз на дзвінок. `summarize` можна повторювати: кожен промпт і кожна мова лягають в окремий файл, наприклад `summary-status-es.md`.

Перша локальна транскрипція завантажить модель Whisper, приблизно 1.6 ГБ.

### Опції call.yaml

| Опція | За замовчуванням | Що означає |
|---|---|---|
| `asr` | `local` | `local` це Whisper на твоєму комп'ютері. `elevenlabs` це хмара, яка вміє розрізняти спікерів |
| `language` | `auto` | Мова запису, можна окремо для доріжки: код, наприклад `de`, список на вибір, наприклад `[es, pt, en]`, або `auto`. Що вужче, то надійніше |
| `summary_language` | `en` | Мова summary. `--lang` має пріоритет |
| `prompt` | `sales` | Назва промпту або шлях до файлу. `--prompt` має пріоритет |
| `tracks` | обов'язково | Хто де записаний: `file`, `stream`, `speaker` або `diarize: true`, `offset` |
| `names` | немає | Перейменовує спікерів без повторної транскрипції |
| `llm_model` | `sonnet` | Модель Claude, наприклад `opus` |
| `asr_model` | залежить від `asr` | Інша модель Whisper або ElevenLabs |

Типові випадки є в [calls/example/call.yaml](calls/example/call.yaml): OBS, кілька людей з одного боку, один спільний файл, окремий файл Zoom на учасника.

## Свій промпт

Створи `prompts/hr.md` у папці, з якої запускаєш команду, і додай `--prompt hr`. Пиши звичайними словами і будь-якою мовою, що саме потрібно і в якій структурі. Твій файл має пріоритет над вбудованим промптом з такою ж назвою. Про таймкоди дбати не треба.

Вбудовані промпти лежать у [prompts/](prompts).

## Як записати дві доріжки в OBS

Окремі доріжки одразу показують, хто говорить.

1. Додай джерела: мікрофон і macOS Audio Capture (системний звук).
2. Edit → Advanced Audio Properties: мікрофону залиш тільки Track 1, системному звуку тільки Track 2.
3. Settings → Output → Advanced → Recording: познач Audio Track 1 і 2, формат mkv.
4. Говори в навушниках. Без них мікрофон чує іншу сторону, і транскрипт виходить брудний.

У `call.yaml` Track 1 це `stream: 0`, Track 2 це `stream: 1`.

## Приватність

- З `asr: local` аудіо не покидає комп'ютер. З `asr: elevenlabs` воно йде в ElevenLabs.
- `summarize` завжди надсилає текст транскрипту в Claude.
- У клоні цього репозиторію папка `calls/` закрита в `.gitignore`, крім прикладу конфігу. В інших місцях подбай про це сам(а).
- У багатьох країнах для запису дзвінка потрібна згода. Спитай наперед.

## Обмеження

- Це рання версія, розроблена на macOS. На Windows її не пробували.
- `asr: local` вважає, що на одній доріжці одна людина і одна мова. Кілька людей на доріжці: `asr: elevenlabs` і `diarize: true`. Для цього потрібен `ELEVENLABS_API_KEY`, і зі справжнім сервісом це ще не перевірено.
- Summary витрачає ліміти твоєї підписки Claude. API-ключі з оточення навмисно не використовуються.
- Мови ті, які знає Whisper, список у `LANGUAGES` в [callnotes.py](callnotes.py). Якість залежить від мови, тому спершу спробуй короткий запис.
- Розпізнавання і summary помиляються. Скрипт попереджає про неіснуючі репліки, час, який модель написала сама, і луну між доріжками. Важливе звіряй із записом.

## Як долучитися

Баги, промпти і pull requests вітаються, українською теж. Почни з [CONTRIBUTING.md](CONTRIBUTING.md) і ніколи не додавай справжні записи чи транскрипти.

## Ліцензія

[MIT](LICENSE)
