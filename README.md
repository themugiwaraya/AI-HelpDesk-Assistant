# AI HelpDesk Assistant

Интеллектуальный ассистент первой линии ИТ-поддержки (MVP) для автоматической классификации входящих обращений, определения типа и приоритета, маршрутизации в группу поддержки, формирования безопасных первичных рекомендаций или уточняющих вопросов и ведения истории заявок.

---

## Бизнес-задача

На первой линии ИТ-поддержки значительная часть времени инженеров уходит на ручную первичную сортировку однотипных и неполных заявок: определение затронутого сервиса, оценку срочности, выбор группы назначения и запрос недостающих деталей у пользователя.

**AI HelpDesk Assistant** автоматизирует первичный triage обращений:
- снижает ручную нагрузку на первичный разбор заявок;
- стандартизирует классификацию, приоритеты и маршрутизацию по единым правилам;
- формирует безопасные первичные шаги самопомощи или структурированные уточняющие вопросы, когда информации недостаточно;
- сохраняет жизненный цикл каждого обращения в локальной базе SQLite с поддержкой истории и повторной обработки при сбоях провайдера.

---

## Основная функциональность

- **Интеллектуальный triage обращений:** автоматическое определение `category`, `type` (`Incident` / `Service Request`), `priority` (`Critical` / `High` / `Medium` / `Low`), обоснования классификации и приоритета, а также безопасных рекомендаций.
- **Строгий структурированный вывод (Structured Output):** схема `AIAnalysis` и доменная карточка `TicketResult` на базе Pydantic v2.
- **Обработка неопределённости:** при нехватке данных модель возвращает `null` в соответствующих классификационных полях, выставляет `needs_clarification = true` и задаёт 1–3 уточняющих вопроса без выдумывания фактов.
- **Надёжное хранение в SQLite (WAL):** сохранение заявки до вызова LLM (`Pending` → `Processing` → `Completed` / `Failed`), поддержка `idempotency_key` и повторная обработка (`reprocess_ticket` / `POST /api/tickets/{ticket_id}/retry`) с сохранением исходного `ticket_id`.
- **Кэширование и защита от дублей:** exact-match кэш в SQLite (`analysis_cache`) с настраиваемым TTL и in-process `SingleFlight` для объединения параллельных одинаковых запросов.
- **Ограничение нагрузки и retry:** in-process `AsyncRateLimiter`, `asyncio.Semaphore`, экспоненциальный backoff с jitter и лимит активных операций `MAX_PENDING_REQUESTS`.
- **История обращений и статистика:**
  - REST API `GET /api/tickets` с поиском по тексту/`ticket_id`, фильтрами по категории, приоритету и статусу обработки, сортировкой от новых к старым и пагинацией на уровне SQLite-запросов.
  - Страница **«История обращений»** в Streamlit UI со статистикой из SQLite (*Всего обращений*, *Успешно обработано*, *Ожидают обработки*, *Ошибки обработки*), поиском, фильтрами, пагинацией, обновлением, просмотром сохранённой карточки и JSON (без повторного вызова LLM), скачиванием JSON и повторной обработкой `Failed`/`Pending` заявок.
- **Изоляция истории в публичном режиме:** в публичной демонстрации (`LOCAL_DEMO_MODE=false`, по умолчанию) каждый посетитель Streamlit видит и может повторно обрабатывать только заявки своей текущей сессии; полная локальная история разрешена только при `LOCAL_DEMO_MODE=true`.

---

## Технологический стек

| Слой | Технологии |
| --- | --- |
| Язык и рантайм | Python `>=3.11` (проверено на Python `3.12.0`) |
| LLM SDK | `google-genai` (официальный асинхронный SDK Google Gemini API) |
| Web UI | `streamlit` (работает напрямую с `TicketService` через `AsyncRuntime`) |
| REST API | `fastapi`, `uvicorn`, `httpx` |
| Валидация и настройки | `pydantic` v2, `python-dotenv` |
| Хранилище и кэш | Встроенный `sqlite3` (stdlib) в режиме `WAL` |
| Тестирование | `pytest`, `pytest-asyncio`, `streamlit.testing.v1.AppTest`, `fastapi.testclient.TestClient` |

---

## Архитектура

Приложение построено вокруг единого асинхронного сервисного слоя (`TicketService`), который одинаково используется как FastAPI-приложением, так и Streamlit UI (через фоновый постоянный event loop в `AsyncRuntime`, что исключает конфликты привязки `asyncio.Lock`, `Semaphore` и `httpx`-клиентов между rerun-ами Streamlit).

```mermaid
flowchart LR
    User["Пользователь / Инженер"] --> UI["Streamlit UI<br/>(ui/streamlit_app.py)"]
    Client["HTTP-клиент"] --> API["FastAPI REST API<br/>(app/main.py)"]

    UI --> Runtime["AsyncRuntime<br/>(единый фоновый asyncio loop)"]
    Runtime --> TS["TicketService<br/>(app/services/ticket_service.py)"]
    API --> TS

    TS -->|"1. Сохранение Pending + idempotency_key<br/>и проверка прав сессии"| DB["SQLite WAL<br/>(app/database.py)"]
    TS -->|"2. Exact-match поиск"| Cache["CacheService<br/>(analysis_cache)"]
    Cache --> DB
    TS -->|"3. SingleFlight + вызов при cache miss"| AI["AIService<br/>(RateLimiter, Semaphore, Retry)"]
    AI -->|"Structured JSON (AIAnalysis)"| Gemini["Google Gemini API"]
    TS -->|"4. Валидация TicketResult,<br/>assignment_group, ticket_id"| DB
```

---

## Структура проекта

```text
.
├── app/
│   ├── config.py               # Загрузка и валидация настроек (.env / env / st.secrets)
│   ├── database.py             # Асинхронная обёртка над sqlite3 (WAL, миграции, индексы, история)
│   ├── exceptions.py           # Доменные исключения без утечек секретов и стектрейсов
│   ├── main.py                 # FastAPI приложение, DI, обработчики ошибок и маршруты
│   ├── metrics.py              # Раздельные метрики процесса (ProcessMetrics) и SQLite (PersistedStats)
│   ├── prompts.py              # Версионированный SYSTEM_PROMPT, few-shot и экранирование ввода
│   ├── schemas.py              # Pydantic v2 схемы (AnalyzeRequest, AIAnalysis, TicketResult, TicketRecord и др.)
│   └── services/
│       ├── ai_service.py       # Интеграция с Gemini API, rate limiter, semaphore, retry/backoff
│       ├── cache_service.py    # Нормализация текста и exact-match кэш в SQLite с TTL
│       └── ticket_service.py   # Жизненный цикл заявок, SingleFlight, изоляция сессий, recovery
├── ui/
│   └── streamlit_app.py        # Streamlit интерфейс («Новое обращение» и «История обращений»)
├── evaluation/
│   ├── test_cases.json         # Набор из 14 кейсов (5 обязательных + 9 дополнительных)
│   ├── run_evaluation.py       # Скрипт оценки на реальном Gemini API (без кэша)
│   ├── results.json            # Фактические результаты прогона evaluation/run_evaluation.py
│   ├── load_test.py            # Нагрузочная симуляция 8 сценариев с mock LLM
│   └── load_results.json       # Фактические результаты нагрузочного тестирования
├── docs/
│   ├── api.md                  # Подробная документация REST API
│   ├── scalability.md          # Архитектура развития до 1 000+ обращений/день
│   └── test_report.md          # Отчёт об оценке качества LLM и нагрузочном тестировании
├── tests/                      # Автотесты (unit, API, service, cache, prompts, schemas, UI AppTest)
├── .env.example                # Шаблон переменных окружения
├── .gitignore                  # Исключение секретов, .venv, *.db и логов
├── .streamlit/config.toml      # Тема и настройки сервера Streamlit
├── pyproject.toml              # Конфигурация проекта и pytest
├── requirements.txt            # Основные зависимости приложения
└── requirements-dev.txt        # Зависимости для разработки и тестирования
```

---

## Логика взаимодействия с LLM

1. **Изоляция системных инструкций и пользовательских данных:**
   - Системные правила (`SYSTEM_PROMPT`, версия `PROMPT_VERSION = "1.0.0"`) передаются отдельно через `GenerateContentConfig.system_instruction`.
   - Пользовательский текст в `build_user_message()` очищается от управляющих символов, экранируется (`html.escape`) и оборачивается в XML-тег `<ticket_description>...</ticket_description>`.
2. **Контролируемая генерация:**
   - `response_mime_type = "application/json"` и `response_json_schema = AIAnalysis.model_json_schema()`.
   - Для текстовых моделей используется низкая `temperature = 0.1` (с учётом моделей, не поддерживающих этот параметр) и `max_output_tokens = 2048`.
3. **Разделение ответственности LLM и backend:**
   - Модель формирует только семантические поля `AIAnalysis`.
   - `ticket_id` (UUID), `assignment_group` (детерминированное сопоставление по `category`), `status = "New"` и `created_at` (UTC) формируются на стороне backend в `TicketResult.from_analysis()`.

---

## Категории и правила приоритетов

### Категории (`Category`) и демонстрационная маршрутизация

| Категория | Назначение | Группа назначения (`assignment_group`) |
| --- | --- | --- |
| `Active Directory` | Учётные записи, пароли, блокировки, права в домене | Поддержка учётных записей |
| `Email / Outlook` | Корпоративная почта, Outlook, отправка и получение писем | Поддержка электронной почты |
| `Network / VPN` | Сетевое подключение, Wi-Fi, VPN, удалённый доступ | Сетевая поддержка |
| `Microsoft 365 / Teams` | Teams, SharePoint, OneDrive, приложения Microsoft 365 | Поддержка Microsoft 365 |
| `IT Services` | Внутренние корпоративные ИС (ERP, порталы, бизнес-сервисы) | Поддержка корпоративных систем |
| `Workstation` | ПК/ноутбук, ОС, периферия и локальное ПО | Поддержка рабочих мест |
| `Other` | Прочие обращения (либо уточнение при не-ИТ запросах) | Первая линия HelpDesk |
| `null` | Данных недостаточно для классификации | Первая линия HelpDesk |

### Типы (`TicketType`) и приоритеты (`Priority`)

- `Incident` — нарушение ранее работавшего сервиса, сбой или ошибка.
- `Service Request` — консультация, запрос доступа, настройки или информации.

| Приоритет | Критерий назначения |
| --- | --- |
| `Critical` | Массовая недоступность критичного сервиса или серьёзная остановка бизнес-процессов компании |
| `High` | Существенное нарушение работы пользователя или подразделения без приемлемого обходного пути |
| `Medium` | Ограничение отдельной функции или работы одного пользователя при наличии обходного пути |
| `Low` | Консультация, информационный запрос или незначительное влияние |
| `null` | Приоритет невозможно обоснованно определить по тексту обращения |

---

## Structured Output и Pydantic

Схемы определены в [app/schemas.py](file:///c:/Users/Алиби/Desktop/AI%20HelpDesk%20Assistant/app/schemas.py) с `ConfigDict(extra="forbid")` (`ANALYSIS_SCHEMA_VERSION = "1.0.0"`):
- `AnalyzeRequest`: валидация длины описания (`3..4000` символов после `strip()`) и опционального `idempotency_key` (до `256` символов).
- `AIAnalysis`: строгие Enum-поля (`Category | None`, `TicketType | None`, `Priority | None`), непустые `reasoning` и `priority_reason`, списки `recommendations` и `clarifying_questions`, а также `@model_validator` инвариантов неопределённости.
- `TicketResult`: расширяет `AIAnalysis` backend-полями `ticket_id`, `assignment_group`, `status` и `created_at` (UTC).
- `TicketRecord`, `TicketListResponse`, `TicketStats`, `HealthResponse`, `ErrorResponse`: контракты хранения, истории, статистики и ошибок.

---

## Обработка неопределённости

При недостатке сведений в тексте обращения в `AIAnalysis` действуют строгие инварианты:
1. Если хотя бы одно из полей `category`, `type` или `priority` равно `null`, поле `needs_clarification` **обязательно** должно быть `true`.
2. Если `needs_clarification = true`, список `clarifying_questions` обязан содержать не менее одного осмысленного уточняющего вопроса (минимум 3 символа и не менее 2 алфавитно-цифровых символов).
3. Результаты с `needs_clarification = true` или с `null` в классификационных полях **никогда не сохраняются в `analysis_cache`**, чтобы не закреплять неопределённый ответ в кэше.

---

## Безопасность

- **Защита секретов:** `GEMINI_API_KEY` хранится через `SecretStr` (`repr=False`), не попадает в логи, ответы API, UI и исключения; `.env` и `.streamlit/secrets.toml` исключены в `.gitignore`.
- **Защита от SQL-инъекций:** все SQLite-запросы в `app/database.py` параметризованы (`?`).
- **Защита от Prompt Injection и опасных советов:** системные правила изолированы от пользовательского текста (`<ticket_description>`), запрещён запрос паролей/MFA/API-ключей и отключение средств защиты.
- **Безопасная обработка ошибок и XSS:** в UI текстовые поля экранируются (`html.escape`), а пользователю возвращаются только контролируемые сообщения на русском языке без стектрейсов.
- **Изоляция истории в публичном режиме:** при `LOCAL_DEMO_MODE=false` (значение по умолчанию):
  - Streamlit UI изолирует заявки, статистику, просмотр карточки и `retry` по `st.session_state["user_session_id"]` с проверкой владельца на уровне `TicketService` (`TicketAccessDeniedError`);
  - `GET /api/tickets` заблокирован и возвращает `403 ACCESS_DENIED`.
  - Полная локальная история разрешена только при явном `LOCAL_DEMO_MODE=true`.

---

## Хранение заявок

Локальное хранилище — SQLite в режиме `WAL` (`PRAGMA journal_mode = WAL`, `PRAGMA busy_timeout = 5000`, `PRAGMA synchronous = NORMAL`) в файле `data/helpdesk.db` (или по пути из `DATABASE_PATH`).

Таблица `tickets` хранит:
- идентификатор `ticket_id`, исходный текст `description`, статус обработки `processing_status` (`Pending`, `Processing`, `Completed`, `Failed`), `result_json`, `idempotency_key`, `error_code`, временные метки `created_at` / `updated_at` (UTC ISO-8601), а также индексируемые колонки `session_id`, `category`, `priority`, `ticket_type`.
- Индексы: уникальный частичный индекс на `idempotency_key`, а также индексы по `created_at DESC`, `(processing_status, created_at DESC)`, `(category, created_at DESC)`, `(priority, created_at DESC)`, `(session_id, created_at DESC)` и `(processing_status, updated_at)`.
- Восстановление после сбоя (`recover_interrupted_tickets`): при старте приложения зависшие в `Processing` заявки безопасно переводятся обратно в `Pending` (`error_code = "INTERRUPTED_RECOVERY"`) без автоматических платных вызовов LLM.

---

## Кэширование

- Exact-match кэш (`CacheService` + таблица `analysis_cache` в SQLite) индексируется SHA-256 ключом от:
  - нормализованного текста (`normalize_ticket_text`: NFKC, удаление небезопасных управляющих символов, схлопывание пробелов, `casefold()` — **без удаления отрицаний, чисел и масштаба проблемы**);
  - `model_name`, `PROMPT_VERSION`, `ANALYSIS_SCHEMA_VERSION`.
- Семантический кэш в MVP намеренно **не используется**, чтобы похожие по формулировке обращения с разным масштабом или наличием обходного пути (например, `Medium` vs `High`/`Critical`) не получали ошибочно одинаковый приоритет.
- TTL задаётся `CACHE_TTL_SECONDS` (по умолчанию `3600` сек; `0` отключает кэш).
- Одновременные идентичные cache-miss запросы внутри одного процесса объединяются через `SingleFlight` с сохранением уникальных `ticket_id` для каждой заявки.

---

## Обработка ошибок

- В `AIService` реализованы `AsyncRateLimiter` (sliding window RPM), `asyncio.Semaphore` (concurrency), таймаут запроса (`LLM_TIMEOUT_SECONDS`), классификация ошибок и экспоненциальный backoff с jitter для транзиентных сбоев (`429` с учётом `Retry-After`, `500/502/503/504`, сетевые/таймаут ошибки и не более 1 повтора при невалидном JSON).
- Ошибки авторизации (`401/403`), отсутствия модели (`404`) и исчерпания дневной квоты (`429` per-day) не ретраятся впустую.
- При любом сбое заявка сохраняется в SQLite (`Failed` или `Pending` при достижении `MAX_PENDING_REQUESTS`), а клиент получает унифицированный `ErrorResponse` с `ticket_id` и возможностью повторной обработки без создания дубля.

---

## Инструкция по запуску

### 1. Подготовка окружения (Windows PowerShell)

```powershell
git clone <repository-url>
cd ai-helpdesk-assistant
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Для запуска автотестов дополнительно установите dev-зависимости:

```powershell
python -m pip install -r requirements-dev.txt
```

### 2. Получение Gemini API key и выбор бесплатной модели

1. Откройте Google AI Studio (раздел управления API-ключами) и создайте ключ для Gemini API.
2. Укажите ключ в локальном файле `.env`:
   ```env
   GEMINI_API_KEY=ваш_ключ_gemini
   GEMINI_MODEL=gemini-2.5-flash
   ```
3. В качестве бесплатной модели по умолчанию настроена `gemini-2.5-flash` (в выпадающем списке UI также доступны `gemini-2.5-flash-lite` и `gemini-2.5-pro`; при оценке качества также проверялась модель `gemini-3.5-flash-lite`, в зависимости от доступности и квот вашего аккаунта Google AI Studio). Перед запуском убедитесь, что выбранная модель доступна для вашего API-ключа.

### 3. Запуск приложений

**Streamlit и FastAPI могут запускаться независимо друг от друга:** Streamlit UI обращается напрямую к `TicketService` и SQLite через `AsyncRuntime` и не требует запущенного FastAPI-сервера.

Запуск Streamlit UI (публичный/безопасный режим с изоляцией сессий по умолчанию):

```powershell
python -m streamlit run ui/streamlit_app.py
```

Запуск Streamlit UI в локальном демонстрационном режиме с полной историей SQLite:

```powershell
$env:LOCAL_DEMO_MODE="true"
python -m streamlit run ui/streamlit_app.py
```

Запуск FastAPI REST API:

```powershell
python -m uvicorn app.main:app --reload
```

Для локальной работы с `GET /api/tickets` установите `LOCAL_DEMO_MODE=true` (в `.env` или в текущей сессии PowerShell перед запуском `uvicorn`).

### 4. Команды запуска тестов и evaluation-скриптов

```powershell
# Автотесты (используют mock LLM и временные базы SQLite)
python -m pytest -v

# Оценка качества на реальном Gemini API (требуется GEMINI_API_KEY; кэш отключён)
python evaluation/run_evaluation.py --suite mandatory --delay-seconds 2.0
python evaluation/run_evaluation.py --suite all --delay-seconds 2.0 --stop-on-quota

# Нагрузочная симуляция сервисного слоя (8 сценариев с mock LLM)
python evaluation/load_test.py
```

---

## REST API

Подробная спецификация маршрутов, параметров, кодов ответов и примеров приведена в [docs/api.md](file:///c:/Users/Алиби/Desktop/AI%20HelpDesk%20Assistant/docs/api.md). После запуска FastAPI интерактивная документация Swagger UI доступна по локальному адресу `/docs`.

| Метод и путь | Назначение |
| --- | --- |
| `GET /health` | Проверка готовности сервиса, SQLite и наличия `GEMINI_API_KEY` без вызова LLM |
| `POST /api/analyze` | Валидация, сохранение, кэш/идемпотентность, анализ через Gemini и возврат `TicketResult` |
| `GET /api/tickets` | Список заявок с `search`, `category`, `priority`, `processing_status`, `limit` (`1..100`), `offset` (только при `LOCAL_DEMO_MODE=true`) |
| `GET /api/tickets/{ticket_id}` | Получение сохранённого `TicketRecord` из SQLite без вызова LLM |
| `POST /api/tickets/{ticket_id}/retry` | Повторная обработка `Failed` или `Pending` заявки с сохранением `ticket_id` |
| `GET /api/metrics` | Агрегированные счётчики процесса и SQLite-статистика без текстов заявок и секретов |

---

## Тестирование

Набор тестов в каталоге `tests/` покрывает:
- **Конфигурацию и схемы** (`test_config.py`, `test_schemas.py`, `test_prompts.py`): загрузка настроек, маскировка ключей, валидаторы `AIAnalysis` и `TicketResult`, проверка системного промпта и XML-экранирования.
- **Кэш и сервисный слой** (`test_cache.py`, `test_ticket_service.py`): нормализация текста, TTL, запрет кэширования при `needs_clarification=true`, `SingleFlight`, `idempotency_key`, лимит нагрузки, восстановление `Processing`, миграция SQLite, индексы, история и изоляция сессий.
- **Интеграцию с LLM** (`test_ai_service.py`): обработка `429`/`503`/таймаутов/невалидного JSON, суточная квота, невалидный API-ключ, `Semaphore` и `AsyncRateLimiter` (с mock-клиентом).
- **REST API** (`test_api.py`): `TestClient` и `httpx.ASGITransport`, `GET /api/tickets`, коды `400`/`403`/`404`/`409`/`422`/`429`/`502`/`503`/`504`, отсутствие утечек секретов.
- **Streamlit UI** (`test_ui.py`): сквозные сценарии `AppTest` (валидация, демо-сценарии, анализ, повторная обработка, история, фильтры, пагинация, статистика, просмотр карточки без LLM и изоляция сессий).
- **Скрипты оценки и нагрузки** (`test_evaluation.py`, `test_load_test.py`).

Текущий результат полного прогона `python -m pytest -v`: **105 passed** (все проверки на временных SQLite БД с mock LLM).

---

## Фактические результаты оценки

Источник фактических данных: [evaluation/results.json](file:///c:/Users/Алиби/Desktop/AI%20HelpDesk%20Assistant/evaluation/results.json) и подробный разбор в [docs/test_report.md](file:///c:/Users/Алиби/Desktop/AI%20HelpDesk%20Assistant/docs/test_report.md).

- **Модель:** `gemini-3.5-flash-lite` (`PROMPT_VERSION = 1.0.0`, `ANALYSIS_SCHEMA_VERSION = 1.0.0`, `cache_used = false`).
- **Обязательный набор (5 сценариев):**
  - `Classification accuracy`: **100.0% (5 / 5)**
  - `JSON validation rate`: **100.0% (5 / 5)**
  - `Success rate`: **100.0% (5 / 5)**
  - Среднее время ответа: **1947.04 мс (1.947 с)**
- **Полный прогон (14 сценариев: 5 обязательных + 9 дополнительных):**
  - Совпадение категории в дополнительном наборе: **100.0% (9 / 9)** (с учётом допустимых категорий для неоднозначных/prompt-injection кейсов)
  - `JSON validation rate`: **100.0% (14 / 14)**
  - `Success rate`: **100.0% (14 / 14)**
  - Среднее время ответа: **2217.96 мс (2.218 с)**
  - Итоговых ошибок API: **0** (3 транзиентных `503` на промежуточных попытках скомпенсированы retry-механизмом).
  - Ручная проверка выявила 4 пограничных нюанса в `needs_clarification` (подробно описаны в [docs/test_report.md](file:///c:/Users/Алиби/Desktop/AI%20HelpDesk%20Assistant/docs/test_report.md)).

---

## Нагрузочное тестирование

Источник фактических данных: [evaluation/load_results.json](file:///c:/Users/Алиби/Desktop/AI%20HelpDesk%20Assistant/evaluation/load_results.json) и [docs/test_report.md](file:///c:/Users/Алиби/Desktop/AI%20HelpDesk%20Assistant/docs/test_report.md).

> **Важно:** нагрузочное тестирование выполнено с использованием **mock LLM** (`mock_delay_seconds = 0.015 с`, ускоренный rate limiter `10000 RPM`, без HTTP-слоя FastAPI) поверх реального сервисного слоя (`TicketService`, `AIService`, `CacheService`, `SQLite`). Оно проверяет поведение локальной конкурентности, кэширования, `SingleFlight`, идемпотентности и сохранности заявок, но **не является** измерением пропускной способности или квот реального Gemini API.

Сводка по 8 сценариям (**8 / 8 пройдено**, `1662` входящих запроса, `1643` сохранённых записей в SQLite, `679` вызовов mock LLM):
- **Сценарий 1 (10 обращений):** `10/10` Completed, `10` вызовов mock LLM, avg `13.21 мс`, P95 `17.22 мс`.
- **Сценарий 2 (100 различных обращений):** `100/100` Completed, `100` вызовов mock LLM, avg `48.82 мс`, P95 `54.52 мс`.
- **Сценарий 3 (500 одинаковых обращений):** `500/500` Completed с уникальными UUID, ровно **1** вызов mock LLM (`cache_hit_rate = 95.0%`, `SingleFlight` + exact-match кэш).
- **Сценарий 4 (1000 смешанных: 500 + 500):** `1000/1000` Completed, **501** вызов mock LLM (`cache_hit_rate = 48.7%`).
- **Сценарий 5 (6 пар семантически похожих с разным влиянием):** `12/12` Completed, `6` вызовов mock LLM, коллизии приоритетов отсутствуют.
- **Сценарий 6 (транзиентные 429 + 503):** `10/10` Completed после `20` автоматических повторов.
- **Сценарий 7 (постоянный сбой LLM + повторная обработка):** `10` заявок сохранены в `Failed` и затем все `10` переведены в `Completed` с сохранением исходных `ticket_id`.
- **Сценарий 8 (20 запросов с одним `idempotency_key` + 1 конфликт):** создана **1** заявка в SQLite, **1** вызов mock LLM, `19` replay, `1` отклонённый конфликт.

---

## Известные ограничения

1. **Бесплатная квота Gemini не гарантирует 1000 уникальных обращений ежедневно:** дневные лимиты (RPD) и лимиты RPM бесплатного тарифа ограничивают объём реальных уникальных запросов без платного биллинга.
2. **LLM может ошибаться и генерировать неточные рекомендации:** возможны ошибки классификации, неточности приоритета на пограничных формулировках и галлюцинации при отсутствии корпоративного контекста.
3. **Защита от Prompt Injection не является абсолютной:** XML-разделители и системные инструкции снижают риск, но не гарантируют 100% устойчивость ко всем возможным техникам атак.
4. **Нет реальной интеграции с корпоративной тикетной системой:** `assignment_group` и `status = "New"` формируются локально как демонстрационная модель без интеграции с Jira Service Management, ServiceNow, Naumen и т. п.
5. **Нет корпоративной базы знаний (RAG):** модель не имеет доступа к внутренним регламентам, инструкциям и актуальному статусу ИТ-сервисов компании.
6. **Нет полноценной авторизации и разграничения доступа (RBAC):** в публичной демонстрации история ограничена текущей браузерной сессией Streamlit, а при сбросе сессии/обновлении вкладки доступ к прежней сессионной истории теряется.
7. **SQLite и локальные блокировки ограничены одним экземпляром приложения:** single-writer SQLite, in-memory `AsyncRateLimiter`, `asyncio.Semaphore` и `SingleFlight` не распределяются между несколькими воркерами или репликами.
8. **Streamlit Community Cloud не гарантирует постоянное хранение локальной базы:** локальный файл SQLite на эфемерной файловой системе облачного контейнера может сбрасываться при перезапуске или пересборке приложения.
9. **Нагрузочные тесты используют mock LLM и не доказывают пропускную способность Gemini API:** показатели в `evaluation/load_results.json` отражают работу локального сервисного слоя и SQLite в условиях симуляции.
10. **Реальные персональные данные не должны передаваться в демонстрационное приложение:** в публичное или тестовое окружение запрещено вводить пароли, токены, коды MFA и конфиденциальные персональные данные (ПДн).

---

## Дальнейшее развитие

Подробная целевая архитектура перехода от локального MVP к корпоративной системе на **1 000+ обращений в день** (включая PostgreSQL, брокер очередей с DLQ, Redis, безопасное кэширование, корреляцию массовых инцидентов, RAG с проверкой актуальности источников, интеграцию с ITSM, Human-in-the-loop и бизнес-метрики) описана в [docs/scalability.md](file:///c:/Users/Алиби/Desktop/AI%20HelpDesk%20Assistant/docs/scalability.md).
