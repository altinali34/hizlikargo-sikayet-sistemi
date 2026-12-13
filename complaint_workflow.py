"""
complaint_workflow.py
=======================

HızlıKargo Müşteri Şikâyet Analiz ve Yönlendirme Sistemi — Uçtan Uca Workflow.

Bu modül, önceki üç teslimatı (tool_layer.py, policy_rag.py, llm_agents.py)
TEK, SABİT (deterministik adım sırası her zaman aynı) ve GÜVENLİ (finansal
karar hiçbir zaman sadece LLM'e bırakılmaz) bir akışta birleştirir:

    1. ŞİKÂYET ALINIR
    2. SINIFLANDIRMA AGENT'I ÇALIŞIR          (llm_agents.ClassificationAgent)
    3. WORKFLOW SİPARİŞ BİLGİSİNİ ÇEKER        (tool_layer.get_order_details)
    4. RAG POLİTİKA KURALINI GETİRİR           (policy_rag.PolicyRAG.query)
    5. CEVAP TASLAĞI ÜRETİLİR                  (llm_agents.DraftResponseAgent)
    ------------------------------------------------------------------------
    6. KARAR KAPISI (GUARDRAIL):
         tazminat_tutari > 500  VEYA  guven_skoru < 0.75  VEYA
         kategori == 'iade_onayi'
         -> DUR, bir insan operatörden [Onayla / Düzenle / Reddet] iste.
       Aksi halde:
         -> cevabı OTOMATİK ONAYLANMIŞ say, ticket'ı KAPAT.

Neden adımlar bu modülde TEK TEK, ayrı fonksiyonlar olarak yazıldı (önceki
llm_agents.process_complaint()'i çağırıp geçmek yerine)?
-----------------------------------------------------------------------------
Çünkü bu görev özellikle "SABİT bir akışta birleştirin" diyor: adım sırası
sistemin kendisinin bir parçası, bir uygulama detayı değil. Her adım kendi
WorkflowAuditEntry'sini üretir; böylece bu akış üzerinden geçen HER şikâyet
için "ne zaman, hangi adımda, ne oldu" sorusu eksiksiz cevaplanabilir — bu da
finansal karar veren bir sistemde denetlenebilirlik (auditability) için
asgari gerekliliktir.

Karar kapısı neden kodda, promptta değil?
-------------------------------------------
LLM'in "bence insana gitmeli/gitmemeli" demesi bir ÖNERİDİR (draft.
insan_onayi_onerisi alanında zaten var), fakat burada ayrıca BAĞIMSIZ,
deterministik bir Python if/else ile yeniden kontrol edilir. Bir LLM
promptu/ağırlığı değişse, bir seferlik halüsinasyon görse ya da context'i
yanlış yorumlasa bile, 500 TL eşiği veya 0.75 güven eşiği YANLIŞLIKLA atlanamaz
— çünkü bu kontrol LLM'in çıktısının bir parçası değil, onu SARAN kod.
"""

from __future__ import annotations

import abc
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from llm_agents import (
    ClassificationAgent,
    ClassificationResult,
    DraftResponseAgent,
    DraftResponseResult,
    LLMAgentError,
    LLMClient,
)
from policy_rag import PolicyRAG, RetrievedChunk, get_policy_rag
from tool_layer import (
    DEFAULT_TICKETS_DB_PATH,
    OrderDetails,
    OrderNotFoundError,
    SupportTicket,
    ToolLayerError,
    close_ticket,
    create_support_ticket,
    flag_for_human_review,
    get_order_details,
    get_support_ticket,
)

logger = logging.getLogger("hizlikargo.complaint_workflow")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)


class WorkflowError(Exception):
    """Bu modüldeki hataların ortak atası."""


# --------------------------------------------------------------------------- #
# Denetim izi (audit trail) — "sabit akış" iddiasının kanıtı
# --------------------------------------------------------------------------- #

@dataclass
class WorkflowAuditEntry:
    step: str
    detail: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


# --------------------------------------------------------------------------- #
# KARAR KAPISI (GUARDRAIL) — tek, saf, bağımsız test edilebilir fonksiyon
# --------------------------------------------------------------------------- #

# RAG'in kullandığı ince-taneli politika kategorileri (Gecikme, Hasar, İade,
# Çift Ödeme, Genel), bu görevin guardrail'inde istenen snake_case
# "kategori" sözlüğüne (ör. 'iade_onayi') eşlenir. Bu eşleme, sınıflandırma
# agent'ının GENİŞ kategorisinden (Kargo/Teslimat, Hasar/İade, ...) değil,
# RAG'in getirdiği EN İLGİLİ politika maddesinden türetilir — çünkü "bu bir
# iade onayı mı" sorusunun gerçek cevabı politika metninde, sınıflandırma
# agent'ının 4 kategorilik geniş etiketinde değil (bkz. llm_agents.py'deki
# "taksonomi uyumsuzluğu" notu; aynı uzlaştırma burada da geçerlidir).
_FINE_POLICY_CATEGORY_TO_SNAKE: dict[str, str] = {
    "Gecikme": "gecikme",
    "Hasar": "hasar",
    "İade": "iade_onayi",
    "Çift Ödeme": "cift_odeme",
    "Genel": "genel",
}

GUARDRAIL_COMPENSATION_THRESHOLD_TL: float = 500.0
GUARDRAIL_CONFIDENCE_THRESHOLD: float = 0.75
GUARDRAIL_ESCALATING_CATEGORY: str = "iade_onayi"


def resolve_fine_category(retrieved: list[RetrievedChunk]) -> str:
    """RAG sonucundaki en alakalı (top-1) politika chunk'ının kategorisini,
    guardrail'in beklediği snake_case sözlüğe çevirir. Hiç sonuç yoksa
    (teorik olarak imkansız ama savunmacı kodlama gereği ele alınır)
    'genel' döner — yani asla sessizce 'iade_onayi' gibi kritik bir
    kategoriye YANLIŞLIKLA düşmez."""
    if not retrieved:
        return "genel"
    return _FINE_POLICY_CATEGORY_TO_SNAKE.get(retrieved[0].chunk.category, "genel")


def evaluate_guardrail(
    *,
    tazminat_tutari: Optional[float],
    guven_skoru: float,
    kategori: str,
) -> tuple[bool, Optional[str]]:
    """Karar kapısının TEK ve SAF uygulaması. Görevde tanımlı üç koşulun
    HER BİRİ bağımsız olarak kontrol edilir ve hangisinin/hangilerinin
    tetiklendiği nedende açıkça belirtilir (sadece True/False değil, NEDEN
    de döner — bir insan operatörün ekranında "neden buradayım" sorusunun
    cevabı hazır olmalı).

    Döner: (insana_git_mi, neden_veya_None)

    NOT (bilinçli kapsam sınırı): Bu kapı AYNEN görevde yazıldığı gibi üç
    koşulla sınırlıdır (tutar > 500, güven < 0.75, kategori == 'iade_onayi').
    Örneğin 'cift_odeme' (çift ödeme) kategorisi burada AYRICA bir koşul
    olarak YOKTUR — sadece tutar eşiğini aşarsa veya güven düşükse insana
    gider. Bu bilinçli bir seçimdir (görevin tanımına sadık kalmak için);
    çift ödeme iddialarının HER ZAMAN insana gitmesi isteniyorsa,
    GUARDRAIL_ESCALATING_CATEGORY'ye 'cift_odeme' de eklenerek (veya bir
    küme halinde genişletilerek) tek satırda genişletilebilir.
    """
    reasons: list[str] = []

    if tazminat_tutari is not None and tazminat_tutari > GUARDRAIL_COMPENSATION_THRESHOLD_TL:
        reasons.append(
            f"tazminat_tutari ({tazminat_tutari:.2f} TL) > {GUARDRAIL_COMPENSATION_THRESHOLD_TL:.0f} TL"
        )

    if guven_skoru < GUARDRAIL_CONFIDENCE_THRESHOLD:
        reasons.append(
            f"guven_skoru ({guven_skoru:.2f}) < {GUARDRAIL_CONFIDENCE_THRESHOLD:.2f}"
        )

    if kategori == GUARDRAIL_ESCALATING_CATEGORY:
        reasons.append(f"kategori == '{GUARDRAIL_ESCALATING_CATEGORY}'")

    if reasons:
        return True, "Karar kapısı tetiklendi: " + " VEYA ".join(reasons) + "."
    return False, None


# --------------------------------------------------------------------------- #
# İnsan operatör arayüzü (terminal / arayüz) — soyutlanmış, test edilebilir
# --------------------------------------------------------------------------- #

@dataclass
class HumanReviewDecision:
    action: Literal["Onayla", "Düzenle", "Reddet"]
    duzenlenmis_metin: Optional[str] = None  # sadece "Düzenle" kararında dolu
    operator_notu: Optional[str] = None


class HumanReviewInterface(abc.ABC):
    """Karar kapısı tetiklendiğinde operatörden [Onayla / Düzenle / Reddet]
    girdisini almaktan sorumlu arayüz. Somutlaştırmaları:
      - CLIHumanReviewInterface: GERÇEK kullanım, terminalden input() okur.
      - ScriptedHumanReviewInterface: SADECE otomatik test için, önceden
        tanımlı kararları sırayla döndürür (bkz. llm_agents.FakeLLMClient
        ile aynı dependency-injection deseni)."""

    @abc.abstractmethod
    def request_decision(
        self,
        *,
        ticket_id: str,
        complaint_text: str,
        classification: ClassificationResult,
        draft: DraftResponseResult,
        reason: str,
    ) -> HumanReviewDecision:
        raise NotImplementedError


class CLIHumanReviewInterface(HumanReviewInterface):
    """Gerçek kullanım: işlemi durdurur, ekrana vakanın özetini basar ve
    terminalden operatörün [Onayla / Düzenle / Reddet] yazmasını BEKLER
    (bloklayan bir `input()` çağrısı — görevde istenen "işlemi durdur ve ...
    girdisi bekle" davranışının birebir karşılığı)."""

    _VALID = {
        "onayla": "Onayla", "1": "Onayla", "a": "Onayla",
        "düzenle": "Düzenle", "duzenle": "Düzenle", "2": "Düzenle", "d": "Düzenle",
        "reddet": "Reddet", "3": "Reddet", "r": "Reddet",
    }

    def request_decision(
        self, *, ticket_id, complaint_text, classification, draft, reason,
    ) -> HumanReviewDecision:
        print("\n" + "=" * 72)
        print(f"[İNSAN ONAYI GEREKİYOR]  Ticket: {ticket_id}")
        print(f"Neden               : {reason}")
        print(f"Kategori / Birim    : {classification.kategori} / {classification.ilgili_birim}")
        print(f"Güven Skoru         : {classification.guven_skoru:.2f}")
        print(f"Şikâyet             : {complaint_text}")
        print(f"Önerilen Tutar (TL) : {draft.onerilen_tutar_tl}")
        print(f"Taslak Cevap        : {draft.musteriye_taslak}")
        print("=" * 72)

        while True:
            raw = input("Kararınız [Onayla / Düzenle / Reddet]: ").strip().lower()
            if raw in self._VALID:
                action = self._VALID[raw]
                break
            print("Geçersiz giriş. 'Onayla', 'Düzenle' veya 'Reddet' yazın.")

        duzenlenmis_metin = None
        if action == "Düzenle":
            duzenlenmis_metin = input("Yeni (düzenlenmiş) cevap metnini girin: ").strip()
            while not duzenlenmis_metin:
                duzenlenmis_metin = input("Boş olamaz, lütfen metni girin: ").strip()

        return HumanReviewDecision(action=action, duzenlenmis_metin=duzenlenmis_metin)


class ScriptedHumanReviewInterface(HumanReviewInterface):
    """SADECE otomatik test/demo için: terminalden girdi beklemek yerine,
    önceden verilmiş bir karar listesini sırayla döndürür. GERÇEK dağıtımda
    KULLANILMAZ — orada CLIHumanReviewInterface (veya bir web arayüzüne
    bağlanan başka bir somutlaştırma) kullanılır."""

    def __init__(self, decisions: list[HumanReviewDecision]):
        self._decisions = list(decisions)
        self._i = 0

    def request_decision(self, **kwargs) -> HumanReviewDecision:
        if self._i >= len(self._decisions):
            raise WorkflowError(
                "ScriptedHumanReviewInterface: tanımlı karar kalmadı "
                f"(beklenenden fazla insan onayı tetiklendi, index={self._i})."
            )
        decision = self._decisions[self._i]
        self._i += 1
        return decision


# --------------------------------------------------------------------------- #
# Workflow sonucu
# --------------------------------------------------------------------------- #

@dataclass
class ComplaintWorkflowResult:
    ticket_id: str
    classification: ClassificationResult
    order: Optional[OrderDetails]
    retrieved_policy: list[RetrievedChunk]
    draft: DraftResponseResult
    guardrail_triggered: bool
    guardrail_reason: Optional[str]
    operator_decision: Optional[HumanReviewDecision]
    final_response: Optional[str]
    final_status: str
    audit_trail: list[WorkflowAuditEntry]


# --------------------------------------------------------------------------- #
# SABİT AKIŞ: adım adım, her adımı audit trail'e işleyerek
# --------------------------------------------------------------------------- #

def run_complaint_workflow(
    complaint_text: str,
    customer_id: str,
    *,
    llm_client: LLMClient,
    human_review: HumanReviewInterface,
    orders_json_path: Optional[Path | str] = None,
    tickets_db_path: Optional[Path | str] = None,
    rag: Optional[PolicyRAG] = None,
) -> ComplaintWorkflowResult:
    """Görevde tanımlı 5 adımı + karar kapısını, HER ZAMAN AYNI SIRADA
    çalıştırır. Adım sırası atlanamaz/yer değiştiremez (fonksiyonun gövdesi
    bunu kod seviyesinde garanti eder)."""

    audit: list[WorkflowAuditEntry] = []
    tickets_kwargs = {"tickets_db_path": tickets_db_path} if tickets_db_path else {}

    # --- ADIM 1: ŞİKÂYET ALINIR ------------------------------------------- #
    if not complaint_text or not complaint_text.strip():
        raise WorkflowError("complaint_text boş olamaz.")
    audit.append(WorkflowAuditEntry("1. Şikâyet Alındı", f"customer_id={customer_id!r}"))
    logger.info("[1/5] Şikâyet alındı (müşteri=%s).", customer_id)

    # --- ADIM 2: SINIFLANDIRMA AGENT'I ÇALIŞIR ---------------------------- #
    classification = ClassificationAgent(llm_client).classify(complaint_text)
    audit.append(WorkflowAuditEntry(
        "2. Sınıflandırma",
        f"kategori={classification.kategori}, birim={classification.ilgili_birim}, "
        f"sipariş={classification.siparis_numarasi}, güven={classification.guven_skoru:.2f}",
    ))
    logger.info("[2/5] Sınıflandırma tamamlandı: %s (güven=%.2f)",
                classification.kategori, classification.guven_skoru)

    # --- ADIM 3: WORKFLOW SİPARİŞ BİLGİSİNİ ÇEKER ------------------------- #
    order: Optional[OrderDetails] = None
    if classification.siparis_numarasi:
        try:
            kwargs = {"orders_json_path": orders_json_path} if orders_json_path else {}
            order = get_order_details(classification.siparis_numarasi, **kwargs)
            audit.append(WorkflowAuditEntry(
                "3. Sipariş Sorgulama",
                f"bulundu: {order.order_id}, tutar={order.amount_tl:.2f} TL, durum={order.status}",
            ))
        except OrderNotFoundError:
            audit.append(WorkflowAuditEntry(
                "3. Sipariş Sorgulama",
                f"'{classification.siparis_numarasi}' bulunamadı, siparişsiz devam edildi.",
            ))
        except ToolLayerError as exc:
            audit.append(WorkflowAuditEntry("3. Sipariş Sorgulama", f"beklenmeyen hata: {exc}"))
    else:
        audit.append(WorkflowAuditEntry("3. Sipariş Sorgulama", "şikâyette sipariş numarası yok, atlandı."))
    logger.info("[3/5] Sipariş sorgulandı: %s", order.order_id if order else "(yok)")

    # --- ADIM 4 + 5: RAG POLİTİKA KURALINI GETİRİR + CEVAP TASLAĞI ÜRETİLİR #
    # (policy_rag sorgusu DraftResponseAgent içinde çağrılır; agent hem RAG
    # retrieval'ı hem de taslak üretimini kapsadığından adım 4 ve 5 burada
    # tek bir agent çağrısıyla, ama audit trail'de AYRI iki adım olarak
    # işlenir — görünür akış sırası değişmez.)
    draft_agent = DraftResponseAgent(llm_client, rag=rag)
    draft, retrieved = draft_agent.generate_draft(complaint_text, order=order)

    audit.append(WorkflowAuditEntry(
        "4. RAG Politika Getirme",
        "; ".join(f"{r.chunk.category} (benzerlik={r.score:.2f})" for r in retrieved) or "(sonuç yok)",
    ))
    logger.info("[4/5] RAG'den %d politika maddesi getirildi.", len(retrieved))

    audit.append(WorkflowAuditEntry(
        "5. Cevap Taslağı Üretimi",
        f"önerilen_tutar={draft.onerilen_tutar_tl}, model_önerisi_insan_onayı={draft.insan_onayi_onerisi}",
    ))
    logger.info("[5/5] Cevap taslağı üretildi (önerilen tutar=%s).", draft.onerilen_tutar_tl)

    # --- TİCKET AÇILIR (workflow katmanının kayıt adımı) ------------------ #
    ticket_id = create_support_ticket(
        customer_id=customer_id,
        category=classification.kategori,
        priority="Orta",  # karar kapısı sonucuna göre aşağıda gerekirse güncellenir
        draft_response=draft.musteriye_taslak,
        status="Açık",
        complaint_text=complaint_text.strip(),
        order_id=classification.siparis_numarasi,
        compensation_amount_tl=draft.onerilen_tutar_tl,
        **tickets_kwargs,
    )
    audit.append(WorkflowAuditEntry("Ticket Açıldı", ticket_id))

    # ----------------------------------------------------------------- #
    # KARAR KAPISI (GUARDRAIL)
    # ----------------------------------------------------------------- #
    fine_category = resolve_fine_category(retrieved)
    triggered, reason = evaluate_guardrail(
        tazminat_tutari=draft.onerilen_tutar_tl,
        guven_skoru=classification.guven_skoru,
        kategori=fine_category,
    )
    audit.append(WorkflowAuditEntry(
        "6. Karar Kapısı (Guardrail)",
        f"kategori(fine)={fine_category} | tetiklendi={triggered} | neden={reason}",
    ))
    logger.info("[Guardrail] tetiklendi=%s (neden=%s)", triggered, reason)

    operator_decision: Optional[HumanReviewDecision] = None
    final_response: Optional[str] = None
    final_status: str

    if triggered:
        # İŞLEMİ DURDUR ve insan operatörden girdi bekle.
        flag_for_human_review(ticket_id, reason or "Karar kapısı tetiklendi.", **tickets_kwargs)
        audit.append(WorkflowAuditEntry("İnsan Onayı Bekleniyor", reason or ""))
        logger.info("İşlem durduruldu, insan operatör kararı bekleniyor (ticket=%s)...", ticket_id)

        operator_decision = human_review.request_decision(
            ticket_id=ticket_id,
            complaint_text=complaint_text,
            classification=classification,
            draft=draft,
            reason=reason or "Karar kapısı tetiklendi.",
        )
        audit.append(WorkflowAuditEntry("Operatör Kararı", operator_decision.action))

        if operator_decision.action == "Onayla":
            final_response = draft.musteriye_taslak
            closed = close_ticket(
                ticket_id, final_response=final_response, resolved_by="İnsan Operatör",
                operator_decision="Onayla", status="Kapatıldı", **tickets_kwargs,
            )
            final_status = closed.status
        elif operator_decision.action == "Düzenle":
            final_response = operator_decision.duzenlenmis_metin
            closed = close_ticket(
                ticket_id, final_response=final_response, resolved_by="İnsan Operatör",
                operator_decision="Düzenle", status="Kapatıldı", **tickets_kwargs,
            )
            final_status = closed.status
        else:  # "Reddet"
            final_response = None
            closed = close_ticket(
                ticket_id, final_response=None, resolved_by="İnsan Operatör",
                operator_decision="Reddet", status="Kapatıldı", **tickets_kwargs,
            )
            final_status = closed.status

        audit.append(WorkflowAuditEntry("Nihai Durum", f"{final_status} (operatör: {operator_decision.action})"))
        logger.info("Ticket %s operatör kararıyla kapatıldı: %s", ticket_id, operator_decision.action)

    else:
        # Guardrail tetiklenmedi: cevabı otomatik onaylanmış say, ticket'ı kapat.
        final_response = draft.musteriye_taslak
        closed = close_ticket(
            ticket_id, final_response=final_response, resolved_by="Otomatik Sistem",
            operator_decision=None, status="Kapatıldı", **tickets_kwargs,
        )
        final_status = closed.status
        audit.append(WorkflowAuditEntry("Nihai Durum", f"{final_status} (otomatik onay)"))
        logger.info("Ticket %s otomatik onaylanıp kapatıldı (karar kapısı tetiklenmedi).", ticket_id)

    return ComplaintWorkflowResult(
        ticket_id=ticket_id,
        classification=classification,
        order=order,
        retrieved_policy=retrieved,
        draft=draft,
        guardrail_triggered=triggered,
        guardrail_reason=reason,
        operator_decision=operator_decision,
        final_response=final_response,
        final_status=final_status,
        audit_trail=audit,
    )


# --------------------------------------------------------------------------- #
# ASENKRON VARYANT — Streamlit (ve benzeri istek/cevap tabanlı) arayüzler için
# --------------------------------------------------------------------------- #
#
# run_complaint_workflow() TERMİNAL/CLI için tasarlandı: karar kapısı
# tetiklendiğinde human_review.request_decision() çağrısı BLOKE EDER (input()
# ile operatör cevabını bekler). Streamlit'in çalışma modeli bambaşka: her
# etkileşimde script baştan sona YENİDEN çalışır, ortada "bekleyen" bir Python
# çağrısı tutulamaz. Bu yüzden Streamlit arayüzü için akışı İKİYE AYIRIYORUZ:
#
#   run_complaint_intake()   : Adım 1-6'yı çalıştırır. Karar kapısı
#                               tetiklenirse ticket'ı "Onay Bekliyor"da
#                               BIRAKIP HEMEN DÖNER (beklemeden) — müşteri
#                               sohbet ekranında "inceleniyor" mesajını görür.
#   resolve_pending_review() : Yönetici panelindeki Onayla/Düzenle/Reddet
#                               butonlarından biri tıklandığında çağrılır,
#                               aynen run_complaint_workflow'un tetiklenmiş
#                               dalındaki mantığı uygular ama tetikleyen
#                               (customer-facing) çağrıdan TAMAMEN ayrı,
#                               sonradan ve bağımsız bir HTTP isteğinde çalışır.
#
# Bu iki fonksiyon birlikte, run_complaint_workflow ile TAM OLARAK AYNI iş
# kurallarını (evaluate_guardrail, close_ticket) kullanır — sadece "operatörü
# bekleme" biçimi (bloklayan vs. iki ayrı istek) değişir.

@dataclass
class GateResult:
    ticket_id: str
    classification: ClassificationResult
    order: Optional[OrderDetails]
    retrieved_policy: list[RetrievedChunk]
    draft: DraftResponseResult
    guardrail_triggered: bool
    guardrail_reason: Optional[str]
    final_response: Optional[str]   # dolu ise: otomatik onaylanıp KAPANMIŞ demektir
    final_status: str               # "Onay Bekliyor" (insan bekleniyor) | "Kapatıldı" (otomatik)
    audit_trail: list[WorkflowAuditEntry]


def run_complaint_intake(
    complaint_text: str,
    customer_id: str,
    *,
    llm_client: LLMClient,
    orders_json_path: Optional[Path | str] = None,
    tickets_db_path: Optional[Path | str] = None,
    rag: Optional[PolicyRAG] = None,
) -> GateResult:
    """Adım 1-6'yı (şikâyet alınır -> sınıflandırma -> sipariş -> RAG ->
    taslak -> karar kapısı) çalıştırır ve BEKLEMEDEN döner. Karar kapısı
    tetiklenirse ticket "Onay Bekliyor" durumunda bırakılır; nihai karar
    daha sonra ayrı bir çağrıyla (resolve_pending_review) uygulanır."""

    audit: list[WorkflowAuditEntry] = []
    tickets_kwargs = {"tickets_db_path": tickets_db_path} if tickets_db_path else {}

    if not complaint_text or not complaint_text.strip():
        raise WorkflowError("complaint_text boş olamaz.")
    audit.append(WorkflowAuditEntry("1. Şikâyet Alındı", f"customer_id={customer_id!r}"))

    classification = ClassificationAgent(llm_client).classify(complaint_text)
    audit.append(WorkflowAuditEntry(
        "2. Sınıflandırma",
        f"kategori={classification.kategori}, güven={classification.guven_skoru:.2f}",
    ))

    order: Optional[OrderDetails] = None
    if classification.siparis_numarasi:
        try:
            kwargs = {"orders_json_path": orders_json_path} if orders_json_path else {}
            order = get_order_details(classification.siparis_numarasi, **kwargs)
            audit.append(WorkflowAuditEntry("3. Sipariş Sorgulama", f"bulundu: {order.order_id}"))
        except OrderNotFoundError:
            audit.append(WorkflowAuditEntry("3. Sipariş Sorgulama", "bulunamadı, siparişsiz devam edildi."))
        except ToolLayerError as exc:
            audit.append(WorkflowAuditEntry("3. Sipariş Sorgulama", f"beklenmeyen hata: {exc}"))
    else:
        audit.append(WorkflowAuditEntry("3. Sipariş Sorgulama", "sipariş numarası yok, atlandı."))

    draft_agent = DraftResponseAgent(llm_client, rag=rag)
    draft, retrieved = draft_agent.generate_draft(complaint_text, order=order)
    audit.append(WorkflowAuditEntry(
        "4. RAG Politika Getirme",
        "; ".join(f"{r.chunk.category}" for r in retrieved) or "(sonuç yok)",
    ))
    audit.append(WorkflowAuditEntry("5. Cevap Taslağı Üretimi", f"önerilen_tutar={draft.onerilen_tutar_tl}"))

    ticket_id = create_support_ticket(
        customer_id=customer_id,
        category=classification.kategori,
        priority="Orta",
        draft_response=draft.musteriye_taslak,
        status="Açık",
        complaint_text=complaint_text.strip(),
        order_id=classification.siparis_numarasi,
        compensation_amount_tl=draft.onerilen_tutar_tl,
        **tickets_kwargs,
    )
    audit.append(WorkflowAuditEntry("Ticket Açıldı", ticket_id))

    fine_category = resolve_fine_category(retrieved)
    triggered, reason = evaluate_guardrail(
        tazminat_tutari=draft.onerilen_tutar_tl,
        guven_skoru=classification.guven_skoru,
        kategori=fine_category,
    )
    audit.append(WorkflowAuditEntry("6. Karar Kapısı (Guardrail)", f"tetiklendi={triggered} | neden={reason}"))

    if triggered:
        flag_for_human_review(ticket_id, reason or "Karar kapısı tetiklendi.", **tickets_kwargs)
        final_response = None
        final_status = "Onay Bekliyor"
        audit.append(WorkflowAuditEntry("İnsan Onayı Bekleniyor", reason or ""))
    else:
        final_response = draft.musteriye_taslak
        closed = close_ticket(
            ticket_id, final_response=final_response, resolved_by="Otomatik Sistem",
            operator_decision=None, status="Kapatıldı", **tickets_kwargs,
        )
        final_status = closed.status
        audit.append(WorkflowAuditEntry("Nihai Durum", f"{final_status} (otomatik onay)"))

    return GateResult(
        ticket_id=ticket_id, classification=classification, order=order,
        retrieved_policy=retrieved, draft=draft, guardrail_triggered=triggered,
        guardrail_reason=reason, final_response=final_response,
        final_status=final_status, audit_trail=audit,
    )


def resolve_pending_review(
    ticket_id: str,
    decision: Literal["Onayla", "Düzenle", "Reddet"],
    *,
    edited_text: Optional[str] = None,
    tickets_db_path: Optional[Path | str] = None,
) -> SupportTicket:
    """Yönetici panelindeki TEK TIKLA onay/düzenle/reddet butonlarının
    çağırdığı fonksiyon. 'Onay Bekliyor' durumundaki bir ticket'ı operatörün
    kararına göre nihai olarak kapatır — run_complaint_workflow'un
    tetiklenmiş dalındaki üç kolun (Onayla/Düzenle/Reddet) birebir aynısıdır,
    sadece karar burada (çok sonra, ayrı bir HTTP isteğinde) geliyor."""
    kwargs = {"tickets_db_path": tickets_db_path} if tickets_db_path else {}

    ticket = get_support_ticket(ticket_id, **kwargs)
    if ticket.status != "Onay Bekliyor":
        raise WorkflowError(
            f"Ticket '{ticket_id}' şu an 'Onay Bekliyor' durumunda değil "
            f"(mevcut durum: {ticket.status}); tekrar sonuçlandırılamaz."
        )

    if decision == "Onayla":
        final_response = ticket.draft_response
    elif decision == "Düzenle":
        if not edited_text or not edited_text.strip():
            raise WorkflowError("'Düzenle' kararı için edited_text boş olamaz.")
        final_response = edited_text.strip()
    elif decision == "Reddet":
        final_response = None
    else:
        raise WorkflowError(f"Geçersiz decision: {decision!r}")

    return close_ticket(
        ticket_id, final_response=final_response, resolved_by="İnsan Operatör",
        operator_decision=decision, status="Kapatıldı", **kwargs,
    )


def print_audit_trail(result: ComplaintWorkflowResult) -> None:
    print(f"\n--- Denetim İzi (Ticket: {result.ticket_id}) ---")
    for entry in result.audit_trail:
        print(f"  [{entry.timestamp}] {entry.step:28s} | {entry.detail}")


# --------------------------------------------------------------------------- #
# Kendi kendini test (self-test) — `python complaint_workflow.py`
# FakeLLMClient (llm_agents) + ScriptedHumanReviewInterface ile, GERÇEK bir
# API çağrısı veya terminal girdisi OLMADAN tüm dallar test edilir:
#   A) Guardrail tetiklenmiyor  -> otomatik onay + kapatma
#   B) Guardrail tutar eşiğinden tetiklenir -> operatör "Onayla"
#   C) Guardrail kategori='iade_onayi'den tetiklenir -> operatör "Düzenle"
#   D) Guardrail güven skorundan tetiklenir -> operatör "Reddet"
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import json as _json
    import sys
    import tempfile

    from llm_agents import FakeLLMClient

    logger.info("complaint_workflow self-test başlıyor (Fake LLM + Scripted operatör, gerçek çağrı YOK)...")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        demo_orders = {
            "siparisler": [
                {  # A: düşük tutarlı gecikme -> otomatik onay beklenir
                    "siparis_no": "HK-200001", "musteri_adi": "Test A", "urun": "Kitap",
                    "tutar_tl": 300.0, "siparis_tarihi": "2026-12-01",
                    "soz_verilen_teslim_tarihi": "2026-12-04", "gercek_teslim_tarihi": "2026-12-06",
                    "durum": "Gecikti - Teslim Edildi", "kargo_firmasi": "HızlıKargo Lojistik",
                    "takip_no": "HKT-A1", "cikis_sehri": "İstanbul", "varis_sehri": "İzmit",
                    "odeme_yontemi": "Kredi Kartı", "odeme_tekrari": False, "notlar": "",
                },
                {  # B: yüksek tutarlı hasar -> tutar eşiğinden insana gider
                    "siparis_no": "HK-200002", "musteri_adi": "Test B", "urun": "Televizyon",
                    "tutar_tl": 8000.0, "siparis_tarihi": "2026-12-01",
                    "soz_verilen_teslim_tarihi": "2026-12-04", "gercek_teslim_tarihi": "2026-12-04",
                    "durum": "Teslim Edildi - Hasarlı", "kargo_firmasi": "Anadolu Kargo",
                    "takip_no": "HKT-B1", "cikis_sehri": "Ankara", "varis_sehri": "Konya",
                    "odeme_yontemi": "Kredi Kartı", "odeme_tekrari": False, "notlar": "",
                },
            ]
        }
        orders_path = tmp_path / "demo_orders.json"
        orders_path.write_text(_json.dumps(demo_orders, ensure_ascii=False), encoding="utf-8")
        tickets_path = tmp_path / "demo_tickets.db"

        llm = FakeLLMClient()
        all_ok = True

        # === SENARYO A: otomatik onay (guardrail tetiklenmemeli) ===
        print("\n### SENARYO A: düşük tutarlı gecikme -> OTOMATİK ONAY ###")
        result_a = run_complaint_workflow(
            "HK-200001 numaralı siparişim 2 gündür gelmedi, ne zaman ulaşır?",
            customer_id="MUS-A", llm_client=llm,
            human_review=ScriptedHumanReviewInterface([]),  # hiç kullanılmamalı
            orders_json_path=orders_path, tickets_db_path=tickets_path,
        )
        print_audit_trail(result_a)
        print("Nihai durum:", result_a.final_status, "| guardrail tetiklendi mi:", result_a.guardrail_triggered)
        if result_a.guardrail_triggered or result_a.final_status != "Kapatıldı" or result_a.final_response is None:
            all_ok = False
            print("!! BEKLENMEDİK: Senaryo A otomatik onaylanıp kapanmalıydı.")

        # === SENARYO B: tutar eşiği tetiklenir, operatör "Onayla" der ===
        print("\n### SENARYO B: yüksek tutarlı hasar -> İNSAN ONAYI, operatör ONAYLAR ###")
        result_b = run_complaint_workflow(
            "HK-200002 numaralı siparişimde televizyon kırık geldi, ekranı çatlamış.",
            customer_id="MUS-B", llm_client=llm,
            human_review=ScriptedHumanReviewInterface([HumanReviewDecision(action="Onayla")]),
            orders_json_path=orders_path, tickets_db_path=tickets_path,
        )
        print_audit_trail(result_b)
        print("Nihai durum:", result_b.final_status, "| guardrail tetiklendi mi:", result_b.guardrail_triggered,
              "| neden:", result_b.guardrail_reason)
        if not result_b.guardrail_triggered or result_b.final_status != "Kapatıldı":
            all_ok = False
            print("!! BEKLENMEDİK: Senaryo B insana gidip 'Onayla' ile kapanmalıydı.")

        # === SENARYO C: kategori 'iade_onayi' tetikler, operatör "Düzenle" der ===
        print("\n### SENARYO C: iade talebi -> İNSAN ONAYI (kategori=iade_onayi), operatör DÜZENLER ###")
        result_c = run_complaint_workflow(
            "Bu ürünü beğenmedim, 14 gün içindeyim, geri göndermek istiyorum.",
            customer_id="MUS-C", llm_client=llm,
            human_review=ScriptedHumanReviewInterface([
                HumanReviewDecision(action="Düzenle", duzenlenmis_metin="(operatör tarafından elle yazılmış nihai cevap)")
            ]),
            orders_json_path=orders_path, tickets_db_path=tickets_path,
        )
        print_audit_trail(result_c)
        print("Nihai durum:", result_c.final_status, "| nihai cevap:", result_c.final_response,
              "| neden:", result_c.guardrail_reason)
        if not result_c.guardrail_triggered or "iade_onayi" not in (result_c.guardrail_reason or ""):
            all_ok = False
            print("!! BEKLENMEDİK: Senaryo C kategori='iade_onayi' yüzünden insana gitmeliydi.")
        if result_c.final_response != "(operatör tarafından elle yazılmış nihai cevap)":
            all_ok = False
            print("!! BEKLENMEDİK: Düzenle kararındaki metin nihai cevaba yansımadı.")

        # === SENARYO D: düşük güven skoru tetikler, operatör "Reddet" der ===
        print("\n### SENARYO D: belirsiz şikâyet -> İNSAN ONAYI (düşük güven), operatör REDDEDER ###")
        result_d = run_complaint_workflow(
            "Bir sorun var ama ne olduğunu tam bilmiyorum, bakar mısınız?",
            customer_id="MUS-D", llm_client=llm,
            human_review=ScriptedHumanReviewInterface([HumanReviewDecision(action="Reddet")]),
            orders_json_path=orders_path, tickets_db_path=tickets_path,
        )
        print_audit_trail(result_d)
        print("Nihai durum:", result_d.final_status, "| nihai cevap:", result_d.final_response,
              "| neden:", result_d.guardrail_reason)
        if not result_d.guardrail_triggered or "guven_skoru" not in (result_d.guardrail_reason or ""):
            all_ok = False
            print("!! BEKLENMEDİK: Senaryo D düşük güven skoru yüzünden insana gitmeliydi.")
        if result_d.final_response is not None:
            all_ok = False
            print("!! BEKLENMEDİK: Reddet kararında nihai cevap None olmalıydı.")

        # === SENARYO E: Streamlit için ASENKRON giriş + sonradan çözümleme ===
        print("\n### SENARYO E: run_complaint_intake (bloklamadan) + resolve_pending_review ###")
        gate = run_complaint_intake(
            "HK-200002 numaralı siparişimde televizyon kırık geldi, ekranı çatlamış.",
            customer_id="MUS-E", llm_client=llm,
            orders_json_path=orders_path, tickets_db_path=tickets_path,
        )
        print("Karar kapısı tetiklendi mi (hemen dönüldü, beklemedi):", gate.guardrail_triggered)
        print("Ara durum:", gate.final_status, "| final_response (henüz yok mu):", gate.final_response)
        if not gate.guardrail_triggered or gate.final_status != "Onay Bekliyor" or gate.final_response is not None:
            all_ok = False
            print("!! BEKLENMEDİK: Senaryo E 'Onay Bekliyor'da bloklamadan beklemeliydi.")

        resolved = resolve_pending_review(gate.ticket_id, "Düzenle", edited_text="(yönetici panelinden girilen nihai cevap)", tickets_db_path=tickets_path)
        print("Sonradan çözümlendi:", resolved.status, "| final_response:", resolved.final_response)
        if resolved.status != "Kapatıldı" or resolved.final_response != "(yönetici panelinden girilen nihai cevap)":
            all_ok = False
            print("!! BEKLENMEDİK: resolve_pending_review doğru kapatmadı.")

        try:
            resolve_pending_review(gate.ticket_id, "Onayla", tickets_db_path=tickets_path)
            all_ok = False
            print("!! BEKLENMEDİK: zaten kapalı bir ticket tekrar çözümlenebildi.")
        except WorkflowError:
            print("OK: zaten kapatılmış bir ticket'ı tekrar çözümleme girişimi doğru şekilde reddedildi.")

        print("\n" + ("TÜM TESTLER BAŞARILI ✅" if all_ok else "BAZI TESTLER BAŞARISIZ ❌"))
        if not all_ok:
            sys.exit(1)
