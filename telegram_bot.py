import inspect
import json
import os
import time
import urllib.request
from pathlib import Path

import tool_layer
from tool_layer import create_support_ticket, list_support_tickets

TICKETS_DB_PATH = getattr(
    tool_layer,
    "TICKETS_DB_PATH",
    getattr(tool_layer, "DEFAULT_DB_PATH", Path(__file__).resolve().parent / "hizlikargo_tickets.db"),
)
API_BASE = "https://api.telegram.org/bot{token}/{method}"


def _tg_call(token: str, method: str, payload: dict | None = None) -> dict:
    url = API_BASE.format(token=token, method=method)
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=35) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _create_ticket_safe(user_id: str, category: str, text: str):
    sig = inspect.signature(create_support_ticket)
    params = sig.parameters
    kwargs = {}

    for name in ("customer_id", "user_id", "musteri_id"):
        if name in params:
            kwargs[name] = user_id
            break

    for name in ("category", "kategori"):
        if name in params:
            kwargs[name] = category
            break

    for name in ("summary", "description", "message", "complaint_text", "text", "aciklama", "ozet"):
        if name in params:
            kwargs[name] = text
            break

    for name in ("priority", "oncelik"):
        if name in params:
            kwargs[name] = "Yüksek" if category.lower() in {"kayıp", "kayip", "çift ödeme", "cift_odeme"} else "Normal"
            break

    for name in ("draft_response", "response_draft", "taslak_cevap"):
        if name in params:
            kwargs[name] = f"Talebiniz ({category}) alındı ve incelemeye yönlendirildi."
            break

    for name in ("tickets_db_path", "db_path"):
        if name in params:
            kwargs[name] = TICKETS_DB_PATH
            break
        
    for name in ("status", "durum"):
        if name in params:
            if category.lower() in {"kayıp", "kayip", "çift ödeme", "cift_odeme"}:
                kwargs[name] = "Onay Bekliyor"
            break    

    return create_support_ticket(**kwargs)

def process_complaint_text(user_id: str, text: str) -> str:
    try:
        import complaint_workflow as cw

        for fn_name in ("run_complaint_intake", "run_complaint_workflow", "process_complaint", "handle_complaint"):
            if hasattr(cw, fn_name):
                fn = getattr(cw, fn_name)
                res = None
                for kwargs in (
                    {"customer_id": user_id, "message": text},
                    {"customer_id": user_id, "complaint_text": text},
                    {"customer_id": user_id, "text": text},
                ):
                    try:
                        res = fn(**kwargs)
                        break
                    except TypeError:
                        continue
                if res is None:
                    break

                ticket_id = getattr(res, "ticket_id", None) or (res.get("ticket_id") if isinstance(res, dict) else "-")
                status = getattr(res, "final_status", None) or (res.get("final_status") if isinstance(res, dict) else "-")
                reason = getattr(res, "guardrail_reason", None) or (res.get("guardrail_reason") if isinstance(res, dict) else None)
                reply = getattr(res, "final_response", None) or (res.get("final_response") if isinstance(res, dict) else None)
                lines = [f"Ticket: {ticket_id} | Durum: {status}"]
                if reason:
                    lines.append(f"Karar kapısı: {reason}")
                if reply:
                    lines.append(reply)
                return "\n".join(lines)

        category = "Kayıp" if "kayıp" in text.lower() or "kayip" in text.lower() else "Genel"
        ticket = _create_ticket_safe(user_id=user_id, category=category, text=text)
        ticket_id = getattr(ticket, "ticket_id", None) or (ticket.get("ticket_id") if isinstance(ticket, dict) else ticket)
        return f"Kaydınız alındı. Ticket: {ticket_id}"
    except Exception as exc:
        return f"İşlem sırasında hata oluştu: {exc}"

def _pending_tickets_count() -> int:
    try:
        pending = list_support_tickets(status="Onay Bekliyor", tickets_db_path=TICKETS_DB_PATH)
    except TypeError:
        try:
            pending = list_support_tickets(status="Onay Bekliyor")
        except TypeError:
            pending = list_support_tickets()
    return len(pending) if pending is not None else 0

def run_polling() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN ortam değişkeni tanımlı değil.")

    offset = 0
    print("Hızlı Kargo Telegram botu dinlemede...")
    while True:
        try:
            res = _tg_call(token, "getUpdates", {"offset": offset, "timeout": 25})
            for upd in res.get("result", []):
                offset = upd["update_id"] + 1
                msg = upd.get("message") or {}
                chat_id = (msg.get("chat") or {}).get("id")
                text = (msg.get("text") or "").strip()
                if not chat_id or not text:
                    continue

                if text == "/start":
                    answer = "Hızlı Kargo destek hattına hoş geldiniz. Şikâyetinizi yazın; /durum ile bekleyen onayları görebilirsiniz."
                elif text == "/durum":
                    answer = f"Onay bekleyen ticket sayısı: {_pending_tickets_count()}"
                else:
                    answer = process_complaint_text(user_id=f"TG-{chat_id}", text=text)

                _tg_call(token, "sendMessage", {"chat_id": chat_id, "text": answer})
        except KeyboardInterrupt:
            break
        except Exception as exc:
            print(f"Polling hatası: {exc}")
            time.sleep(3)


if __name__ == "__main__":
    run_polling()
