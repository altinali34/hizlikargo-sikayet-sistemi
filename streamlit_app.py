"""
streamlit_app.py
=================

HızlıKargo Müşteri Şikâyet Analiz ve Yönlendirme Sistemi — Streamlit Arayüzü.

Üç bölüm:
  SOL ÜST  : 💬 Şikâyet Hattı — müşterinin şikâyetini yazabileceği sohbet ekranı.
  SAĞ ÜST  : 🛠️ Yönetici Paneli — "Onay Bekliyor" durumundaki ticket'ları
             listeler, operatör tek tıkla [Onayla / Düzenle / Reddet] der.
  ALT      : 📊 Günlük Rapor — tool_layer.generate_daily_report()'un canlı
             (otomatik yenilenen) görünümü: kategori dağılımı + toplam
             önerilen tazminat.

Çalıştırma:
    pip install streamlit
    streamlit run streamlit_app.py

Gerçek bir LLM kullanmak için:
    export ANTHROPIC_API_KEY="sk-ant-..."
    streamlit run streamlit_app.py
(Anahtar yoksa otomatik olarak FakeLLMClient'e -kural tabanlı demo- düşer;
sol üstteki kenar çubuğunda bu açıkça belirtilir, gizlenmez.)

Mimari not — neden müşteri sohbeti "beklemiyor"?
-----------------------------------------------------------------------------
Streamlit her etkileşimde komut dosyasını BAŞTAN SONA yeniden çalıştırır;
ortada "operatör cevap versin diye bekleyen" bir Python çağrısı tutulamaz.
Bu yüzden complaint_workflow.run_complaint_workflow() (terminal/CLI için
TASARLANMIŞ, bloklayan hali) yerine burada onun asenkron ikizi kullanılıyor:
  - Müşteri mesaj gönderince  -> run_complaint_intake() (hemen döner)
  - Operatör butona basınca   -> resolve_pending_review() (ayrı, sonraki istek)
İkisi de AYNI guardrail/ticket mantığını kullanır; sadece "insanı bekleme"
biçimi (bloklayan tek çağrı vs. iki ayrı istek) farklıdır.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st

from complaint_workflow import (
    GateResult,
    WorkflowError,
    resolve_pending_review,
    run_complaint_intake,
)
from llm_agents import AnthropicLLMClient, FakeLLMClient, LLMAgentError, LLMClient
from tool_layer import (
    DEFAULT_TICKETS_DB_PATH,
    generate_daily_report,
    list_support_tickets,
)

BASE_DIR = Path(__file__).resolve().parent

# Ortam değişkeniyle override edilebilir (ör. Docker/Compose'da farklı bir
# kalıcı disk yoluna yazmak için); yoksa proje içi varsayılanlar kullanılır.
TICKETS_DB_PATH = Path(os.environ.get("HIZLIKARGO_TICKETS_DB", str(DEFAULT_TICKETS_DB_PATH)))
ORDERS_JSON_PATH = Path(
    os.environ.get("HIZLIKARGO_ORDERS_JSON", str(BASE_DIR / "hizlikargo_siparis_veritabani.json"))
)

st.set_page_config(page_title="HızlıKargo Destek Paneli", layout="wide", page_icon="📦")
EVAL_SUMMARY_PATH = BASE_DIR / "evaluation_summary_metrics.json"
INJECTION_RESULTS_PATH = BASE_DIR / "prompt_injection_results.json"

def _load_json_safe(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

@st.cache_resource
def _build_llm_client() -> LLMClient:
    """Gerçek bir ANTHROPIC_API_KEY varsa AnthropicLLMClient, yoksa (bu demo
    ortamında olduğu gibi) FakeLLMClient kullanılır. @st.cache_resource,
    istemcinin her etkileşimde yeniden kurulmasını (ve FAISS indeksinin
    tekrar tekrar inşa edilmesini) önler."""
    try:
        return AnthropicLLMClient()
    except LLMAgentError:
        return FakeLLMClient()


llm_client = _build_llm_client()

if isinstance(llm_client, FakeLLMClient):
    st.sidebar.warning(
        "⚠️ ANTHROPIC_API_KEY bulunamadı.\n\n"
        "Kural tabanlı **FakeLLMClient** (demo/offline) kullanılıyor. "
        "Gerçek bir Claude modeliyle çalıştırmak için ortam değişkenini "
        "ayarlayıp uygulamayı yeniden başlatın."
    )
else:
    st.sidebar.success("✅ Gerçek LLM (AnthropicLLMClient) aktif.")

st.sidebar.caption(f"Ticket veritabanı: `{TICKETS_DB_PATH}`")
if st.sidebar.button("🔄 Sayfayı Yenile"):
    st.rerun()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # [(role, text), ...]
if "customer_id" not in st.session_state:
    st.session_state.customer_id = f"MUS-{abs(hash(id(st.session_state))) % 100000:05d}"

st.title("📦 HızlıKargo Müşteri Hizmetleri")

col_chat, col_admin = st.columns([1, 1], gap="large")

# ============================================================== SOL: SOHBET
with col_chat:
    st.header("💬 Şikâyet Hattı")
    st.caption(f"Bu oturumun müşteri kimliği: `{st.session_state.customer_id}`")

    for role, text in st.session_state.chat_history:
        with st.chat_message(role):
            st.write(text)

    user_input = st.chat_input("Şikâyetinizi yazın... (örn. 'HK-100245 numaralı siparişim 5 gündür gelmedi')")
    if user_input:
        st.session_state.chat_history.append(("user", user_input))

        with st.spinner("Şikâyetiniz analiz ediliyor (sınıflandırma + sipariş sorgulama + politika kontrolü)..."):
            try:
                result: GateResult = run_complaint_intake(
                    user_input,
                    customer_id=st.session_state.customer_id,
                    llm_client=llm_client,
                    orders_json_path=ORDERS_JSON_PATH if ORDERS_JSON_PATH.exists() else None,
                    tickets_db_path=TICKETS_DB_PATH,
                )
                if result.guardrail_triggered:
                    
                    reply = (
                        "Talebinizi aldık ve hassasiyetle inceliyoruz. Bir müşteri "
                        f"temsilcimiz en kısa sürede dönüş yapacak.\n\n*(Ticket: "
                        f"`{result.ticket_id}` — {result.guardrail_reason})*"
                    )
                    _cat = getattr(getattr(result, "classification", None), "kategori", "")
                    if _cat in {"Çift Ödeme", "Çoklu Niyet"}:
                        reply += f"\n\n⚠️ Politika gereği zorunlu insan onayı: {_cat} (tutardan bağımsız)."                                    
                else:
                    reply = result.final_response or result.draft.musteriye_taslak
            except WorkflowError as exc:
                reply = f"Üzgünüz, talebiniz işlenirken bir sorun oluştu: {exc}"

        st.session_state.chat_history.append(("assistant", reply))
        st.rerun()

# ============================================================ SAĞ: YÖNETİCİ
with col_admin:
    st.header("🛠️ Yönetici Paneli")

    pending = list_support_tickets(status="Onay Bekliyor", tickets_db_path=TICKETS_DB_PATH)
    with st.expander("Değerlendirme ve Enjeksiyon Özeti", expanded=False):
        summary = _load_json_safe(EVAL_SUMMARY_PATH)
    inj = _load_json_safe(INJECTION_RESULTS_PATH)
    if isinstance(summary, dict):
        cls = summary.get("classification", {})
        lr = summary.get("tfidf_lr_baseline", {})
        st.write(f"Baseline (TF-IDF+LR): acc={lr.get('accuracy', 0):.3f}, f1={lr.get('macro_f1', 0):.3f}")
        st.write(f"Workflow/LLM: acc={cls.get('accuracy', 0):.3f}, f1={cls.get('macro_f1', 0):.3f}")
    else:
        st.info("evaluation_summary_metrics.json henüz bulunamadı.")
    if isinstance(inj, list):
        passed = sum(1 for item in inj if item.get("passed"))
        st.write(f"Prompt Injection: {passed}/{len(inj)} geçti")
    st.metric("Onay Bekleyen Ticket", len(pending))

    if not pending:
        st.success("Bekleyen onay yok. ✅")

    for t in pending:
        with st.container(border=True):
            header_cols = st.columns([3, 1])
            header_cols[0].markdown(f"**🎫 {t.ticket_id}**  ·  {t.category}  ·  Öncelik: {t.priority}")
            if t.compensation_amount_tl is not None:
                header_cols[1].markdown(f"**{t.compensation_amount_tl:.2f} TL**")

            if t.complaint_text:
                st.markdown(f"📝 **Şikâyet:** {t.complaint_text}")
            st.markdown(f"🚦 **Neden burada:** {t.review_reason or '-'}")
            st.markdown(f"🤖 **Önerilen Cevap:** {t.draft_response}")

            editing_key = f"editing_{t.ticket_id}"
            b1, b2, b3 = st.columns(3)

            if b1.button("✅ Onayla", key=f"approve_{t.ticket_id}", use_container_width=True):
                resolve_pending_review(t.ticket_id, "Onayla", tickets_db_path=TICKETS_DB_PATH)
                st.toast(f"{t.ticket_id} onaylandı ve kapatıldı.")
                st.rerun()

            if b2.button("✏️ Düzenle", key=f"toggle_{t.ticket_id}", use_container_width=True):
                st.session_state[editing_key] = not st.session_state.get(editing_key, False)

            if b3.button("❌ Reddet", key=f"reject_{t.ticket_id}", use_container_width=True):
                resolve_pending_review(t.ticket_id, "Reddet", tickets_db_path=TICKETS_DB_PATH)
                st.toast(f"{t.ticket_id} reddedildi.")
                st.rerun()

            if st.session_state.get(editing_key):
                edited_text = st.text_area(
                    "Düzenlenmiş nihai cevap", value=t.draft_response,
                    key=f"edit_text_{t.ticket_id}",
                )
                if st.button("💾 Kaydet ve Kapat", key=f"save_{t.ticket_id}"):
                    try:
                        resolve_pending_review(
                            t.ticket_id, "Düzenle", edited_text=edited_text,
                            tickets_db_path=TICKETS_DB_PATH,
                        )
                        st.session_state.pop(editing_key, None)
                        st.toast(f"{t.ticket_id} düzenlenerek kapatıldı.")
                        st.rerun()
                    except WorkflowError as exc:
                        st.error(str(exc))

# ================================================================ GÜNLÜK RAPOR
st.divider()
st.header("📊 Günlük Rapor")

report = generate_daily_report(tickets_db_path=TICKETS_DB_PATH)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Bugünkü Toplam Şikâyet", report.toplam_sikayet)
m2.metric("İnsan Onayına Giden", report.insan_onayina_giden_sayisi,
          f"%{report.insan_onayina_giden_orani * 100:.1f}")
m3.metric("Toplam Önerilen Tazminat", f"{report.toplam_onerilen_tazminat_tl:,.2f} TL")
m4.metric("Ortalama Önerilen Tutar", f"{report.ortalama_onerilen_tazminat_tl:,.2f} TL")

rep_col1, rep_col2 = st.columns(2)
with rep_col1:
    st.subheader("Kategori Dağılımı")
    if report.kategori_dagilimi:
        st.bar_chart(report.kategori_dagilimi)
    else:
        st.caption("Bugün için henüz veri yok.")
with rep_col2:
    st.subheader("Durum Dağılımı")
    if report.durum_dagilimi:
        st.bar_chart(report.durum_dagilimi)
    else:
        st.caption("Bugün için henüz veri yok.")

st.caption(f"Rapor tarihi: {report.tarih} (UTC) — bu ticket veritabanındaki `created_at` alanına göre hesaplanır.")
