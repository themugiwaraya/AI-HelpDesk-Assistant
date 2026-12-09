# Документация REST API — AI HelpDesk Assistant

Базовый URL при локальном запуске: `http://127.0.0.1:8000`  
Интерактивная OpenAPI-документация (Swagger UI): `GET /docs`, схема: `GET /openapi.json`.

> **Примечание по безопасности:** в MVP отсутствует встроенная система авторизации. По умолчанию (`LOCAL_DEMO_MODE=false`) общий список истории `GET /api/tickets` заблокирован (`403 ACCESS_DENIED`), чтобы исключить случайную публикацию истории обращений в интернете. Включайте `LOCAL_DEMO_MODE=true` исключительно для локального запуска на `127.0.0.1`.

---

## Единый формат ошибок (`ErrorResponse`)

Все ошибки API возвращаются в единой структуре без внутренних стектрейсов и секретов:

```json
{
  "error_code": "TICKET_NOT_FOUND",
  "message": "Заявка с указанным идентификатором не найдена.",
  "ticket_id": null,
  "processing_status": null,
  "details": null
}
```

---

## 1. Проверка состояния сервиса — `GET /health`

Проверяет доступность локального SQLite-хранилища и наличие конфигурации Gemini API **без выполнения платных вызовов к LLM** и без раскрытия ключа.

### Ответ `200 OK`

```json
{
  "status": "ok",
  "storage_available": true,
  "llm_configured": true,
  "llm_model": "gemini-2.5-flash"
}
```

При недоступности SQLite возвращается `503 Service Unavailable` со `status: "degraded"`.

---

## 2. Анализ обращения — `POST /api/analyze`

Валидирует описание, сохраняет заявку в SQLite до вызова LLM, проверяет `idempotency_key` и exact-match кэш, запускает анализ и возвращает карточку `TicketResult`.

### Тело запроса (`AnalyzeRequest`)

```json
{
  "description": "Не подключается корпоративный VPN из дома, ошибка 809.",
  "idempotency_key": "client-req-001"
}
```

- `description` (string, обязательное): `3..4000` символов после обрезки пробелов.
- `idempotency_key` (string | null, опционально): до `256` символов.
- Дополнительные поля запрещены (`422 VALIDATION_ERROR`).

### Успешный ответ `200 OK` (`TicketResult`)

```json
{
  "category": "Network / VPN",
  "type": "Incident",
  "priority": "High",
  "recommendations": [
    "Проверьте доступ к интернету и перезапустите корпоративный VPN-клиент.",
    "При сохранении ошибки передайте код ошибки специалисту HelpDesk."
  ],
  "reasoning": "Зафиксирован сбой подключения к корпоративному VPN-сервису.",
  "priority_reason": "Удалённый доступ сотрудника заблокирован, обходной путь не указан.",
  "needs_clarification": false,
  "clarifying_questions": [],
  "ticket_id": "2c8d3f24-6d4b-4e64-9a4b-6f59f9d6c21b",
  "assignment_group": "Сетевая поддержка",
  "status": "New",
  "created_at": "2026-12-09T11:30:00.000000Z"
}
```

### Типичные коды ошибок

- `400 INVALID_JSON` — некорректный синтаксис JSON.
- `409 IDEMPOTENCY_CONFLICT` — повторное использование `idempotency_key` с другим текстом.
- `422 VALIDATION_ERROR` — ошибка валидации полей.
- `429 LOAD_LIMIT_REACHED` — превышен локальный лимит `MAX_PENDING_REQUESTS`; заявка сохранена в статусе `Pending` и в ответе возвращён `ticket_id`.
- `502 LLM_RESPONSE_ERROR` / `INVALID_AI_ANALYSIS` — некорректный или заблокированный ответ LLM; заявка сохранена в `Failed` с `ticket_id`.
- `503 LLM_UNAVAILABLE` / `LLM_RATE_LIMIT` / `CONFIGURATION_ERROR` — сбой провайдера, квота или отсутствие ключа; заявка сохранена в `Failed` с `ticket_id`.
- `504 LLM_TIMEOUT` — таймаут LLM; заявка сохранена в `Failed` с `ticket_id`.

---

## 3. История обращений — `GET /api/tickets`

Возвращает список заявок, отсортированный от новых к старым (`created_at DESC`), и общее количество записей `total`, соответствующее применённым фильтрам. Фильтрация и пагинация выполняются напрямую параметризованными SQL-запросами в SQLite.

> **Ограничение доступа:** требует `LOCAL_DEMO_MODE=true`. При `LOCAL_DEMO_MODE=false` возвращает `403 Forbidden` (`ACCESS_DENIED`).

### Параметры запроса (Query)

| Параметр | Тип | По умолчанию | Описание |
| --- | --- | --- | --- |
| `search` | `string \| null` | `null` | Поиск без учёта регистра по тексту обращения (`description`) или `ticket_id` (до 200 символов) |
| `category` | `Category \| null` | `null` | Фильтр по категории (`Active Directory`, `Email / Outlook`, `Network / VPN`, `Microsoft 365 / Teams`, `IT Services`, `Workstation`, `Other`) |
| `priority` | `Priority \| null` | `null` | Фильтр по приоритету (`Critical`, `High`, `Medium`, `Low`) |
| `processing_status` | `ProcessingStatus \| null` | `null` | Фильтр по статусу обработки (`Pending`, `Processing`, `Completed`, `Failed`) |
| `limit` | `integer` | `20` | Количество записей на странице (`1..100`) |
| `offset` | `integer` | `0` | Смещение для пагинации (`>= 0`) |

### Пример запроса

```http
GET /api/tickets?search=VPN&priority=High&limit=20&offset=0
```

### Ответ `200 OK` (`TicketListResponse`)

```json
{
  "items": [
    {
      "ticket_id": "2c8d3f24-6d4b-4e64-9a4b-6f59f9d6c21b",
      "description": "Не подключается корпоративный VPN из дома, ошибка 809.",
      "processing_status": "Completed",
      "result": {
        "category": "Network / VPN",
        "type": "Incident",
        "priority": "High",
        "recommendations": [
          "Проверьте доступ к интернету и перезапустите корпоративный VPN-клиент."
        ],
        "reasoning": "Зафиксирован сбой подключения к корпоративному VPN-сервису.",
        "priority_reason": "Удалённый доступ сотрудника заблокирован, обходной путь не указан.",
        "needs_clarification": false,
        "clarifying_questions": [],
        "ticket_id": "2c8d3f24-6d4b-4e64-9a4b-6f59f9d6c21b",
        "assignment_group": "Сетевая поддержка",
        "status": "New",
        "created_at": "2026-12-09T11:30:00.000000Z"
      },
      "idempotency_key": null,
      "error_code": null,
      "created_at": "2026-12-09T11:30:00.000000Z",
      "updated_at": "2026-12-09T11:30:01.250000Z",
      "cache_hit": false,
      "status_message": null
    }
  ],
  "total": 1,
  "limit": 20,
  "offset": 0
}
```

### Коды ошибок

- `403 ACCESS_DENIED` — попытка вызова при `LOCAL_DEMO_MODE=false`.
- `422 VALIDATION_ERROR` — некорректные значения `limit`, `offset` или enum-фильтров.
- `503 DATABASE_ERROR` — локальное хранилище SQLite недоступно.

---

## 4. Получение состояния заявки — `GET /api/tickets/{ticket_id}`

Возвращает сохранённую запись `TicketRecord` из SQLite без повторного вызова LLM.

- `200 OK` — `TicketRecord`.
- `403 ACCESS_DENIED` — заявка принадлежит пользовательской сессии при `LOCAL_DEMO_MODE=false`.
- `404 TICKET_NOT_FOUND` — заявка с таким UUID не найдена.
- `422 VALIDATION_ERROR` — некорректный UUID.

---

## 5. Повторная обработка заявки — `POST /api/tickets/{ticket_id}/retry`

Повторно запускает анализ для заявки в статусе `Failed` или `Pending` с сохранением исходного `ticket_id`. Для уже завершённой заявки (`Completed`) возвращает сохранённый результат без вызова LLM.

- `200 OK` — `TicketRecord`.
- `403 ACCESS_DENIED` — заявка принадлежит пользовательской сессии при `LOCAL_DEMO_MODE=false`.
- `404 TICKET_NOT_FOUND` — заявка не найдена.
- `409 TICKET_STATE_CONFLICT` — заявка уже находится в обработке (`Processing`).
- `429` / `502` / `503` / `504` — контролируемый `ErrorResponse` при повторном сбое.

---

## 6. Технические метрики — `GET /api/metrics`

Возвращает агрегированные счётчики текущего процесса (`process`) и фактическую статистику SQLite (`persisted`) без текстов обращений, пользовательских данных и секретов.
