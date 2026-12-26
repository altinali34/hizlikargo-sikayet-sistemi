"""
llm_agents.py
==============

HızlıKargo Müşteri Şikâyet Analiz ve Yönlendirme Sistemi — LLM Agent Katmanı.

Bu modül iki agent'ı, her ikisi de SERBEST METİN değil YAPILANDIRILMIŞ
(Pydantic ile doğrulanmış) çıktı üretecek şekilde programlar:

  1. ClassificationAgent  — şikâyeti Kategori / İlgili Birim / Sipariş
     Numarası / Güven Skoru olarak sınıflandırır.
  2. DraftResponseAgent   — şikâyeti, tool_layer'dan gelen sipariş detayını
     ve policy_rag'dan gelen politika maddesini birleştirip empatik bir
     Cevap Taslağı + Önerilen Tazminat/İade Tutarı üretir.

Claude (Anthropic API) için "yapılandırılmış çıktı" nasıl elde edilir?
------------------------------------------------------------------------
OpenAI'nin aksine Claude'da yerleşik bir "JSON mode" yoktur. Bunun yerine
SEKTÖRDE YERLEŞİK pratik şudur: Pydantic modelinin JSON Schema'sını bir
"tool" (araç) tanımı olarak Claude'a verip `tool_choice` ile modeli O ARACI
ÇAĞIRMAYA ZORLARIZ. Model, serbest metin yerine şemaya uyan bir JSON argüman
üretmek zorunda kalır. Dönen `tool_use.input` sözlüğü, ekstra bir güvenlik
katmanı olarak YİNE DE Pydantic ile doğrulanır — çünkü JSON Schema sadece
tip/zorunluluk kontrolü yapar, bizim özel kurallarımızı (ör. "İlgili Birim,
Kategori ile tutarlı olmalı", "sipariş numarası HK-XXXXXX biçiminde olmalı")
YAKALAYAMAZ. Bu modüldeki `field_validator` / `model_validator`'lar tam
olarak bu ikinci katmanı sağlar.

Bu dosyanın önceki iki teslimatla ilişkisi:
  - tool_layer.py   -> get_order_details, create_support_ticket,
                       flag_for_human_review, HUMAN_REVIEW_COMPENSATION_THRESHOLD_TL
  - policy_rag.py   -> PolicyRAG (chunking + FAISS), GROUNDED_SYSTEM_INSTRUCTIONS

Bağımlılıklar: pydantic>=2, (gerçek kullanım için) anthropic SDK. Bu ikisi de
pip ile, model ağırlığı indirmeden kurulabilir.
"""

from __future__ import annotations

import abc
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Type, TypeVar

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from policy_rag import (
    GROUNDED_SYSTEM_INSTRUCTIONS,
    PolicyRAG,
    RetrievedChunk,
    get_policy_rag,
)
from tool_layer import (
    DEFAULT_TICKETS_DB_PATH,
    HUMAN_REVIEW_COMPENSATION_THRESHOLD_TL,
    OrderDetails,
    OrderNotFoundError,
    ToolLayerError,
    create_support_ticket,
    flag_for_human_review,
    get_order_details,
    get_support_ticket,
)

logger = logging.getLogger("hizlikargo.llm_agents")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)


# --------------------------------------------------------------------------- #
# Hata tipleri
# --------------------------------------------------------------------------- #

class LLMAgentError(Exception):
    """Bu modüldeki tüm hataların ortak atası."""


class StructuredOutputError(LLMAgentError):
    """Model, izin verilen deneme sayısı içinde şemaya uyan ve Pydantic
    doğrulamasından geçen bir çıktı üretemediğinde fırlatılır. Bunu
    yutup rastgele bir varsayılana düşmek yerine açıkça fırlatıyoruz, çünkü
    bu durumda agent/workflow'un müşteriye YANLIŞ bir cevap göndermesindense
    sürecin durup bir insana düşmesi çok daha güvenlidir."""


class MissingAPIKeyError(LLMAgentError):
    """ANTHROPIC_API_KEY ayarlanmadan gerçek bir LLM çağrısı yapılmaya
    çalışıldığında fırlatılır."""


# --------------------------------------------------------------------------- #
# 1) SINIFLANDIRMA AGENT'I — Pydantic çıktı şeması
# --------------------------------------------------------------------------- #

KategoriLiteral = Literal[
    "Kargo/Teslimat", "Hasar/İade", "Ödeme/Fatura",
    "Gecikme", "Hasar", "İade", "Çift Ödeme", "Çoklu Niyet", "Belirsiz", "Diğer"
]


_CATEGORY_TO_DEPARTMENT: dict[str, str] = {
    "Kargo/Teslimat": "Lojistik ve Teslimat Birimi",
    "Hasar/İade": "Hasar ve İade Birimi",
    "Ödeme/Fatura": "Finans ve Muhasebe Birimi",
    "Diğer": "Genel Müşteri Hizmetleri",
}

_ORDER_ID_PATTERN = re.compile(r"HK-?\s*(\d{4,8})", re.IGNORECASE)


class ClassificationResult(BaseModel):
    """Sınıflandırma ve Yönlendirme Agent'ının çıktısı."""

    kategori: KategoriLiteral = Field(
        ...,
        description=(
            "Şikâyetin ana kategorisi. Kesinlikle şu dört değerden biri "
            "olmalı: 'Kargo/Teslimat', 'Hasar/İade', 'Ödeme/Fatura', 'Diğer'."
        ),
    )
    ilgili_birim: str = Field(
        ...,
        description=(
            "Şikâyetin yönlendirileceği birim. Kategoriyle tutarlı olmalı: "
            "Kargo/Teslimat->Lojistik ve Teslimat Birimi, "
            "Hasar/İade->Hasar ve İade Birimi, "
            "Ödeme/Fatura->Finans ve Muhasebe Birimi, Diğer->Genel Müşteri Hizmetleri."
        ),
    )
    siparis_numarasi: Optional[str] = Field(
        None,
        description=(
            "Şikâyet metninde AÇIKÇA geçiyorsa HK-XXXXXX biçiminde sipariş "
            "numarası; metinde yoksa null bırak, ASLA uydurma."
        ),
    )
    guven_skoru: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Bu sınıflandırmaya duyulan güven, 0.0-1.0 arası. Metin belirsiz, "
            "çok niyetli veya sipariş bilgisi eksikse düşük (<0.6) ver."
        ),
    )
    kisa_gerekce: Optional[str] = Field(
        None,
        description="Bu kategori/birimin neden seçildiğine dair tek cümlelik kısa gerekçe (opsiyonel, denetim amaçlı).",
    )
    tespit_edilen_niyetler: list[str] = Field(
        default_factory=list,
        description=(
            "Şikâyette tespit edilen tüm niyetler (örn. ['Gecikme', 'Hasar']). "
            "Tek niyetli şikâyetlerde tek elemanlı liste döndür."
        ),
    )

    @field_validator("siparis_numarasi")
    @classmethod
    def _normalize_order_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not str(v).strip():
            return None
        m = _ORDER_ID_PATTERN.search(str(v))
        if not m:
            # Tanınmayan bir biçim geldiyse (ör. model serbest bir cümle
            # yazdıysa) sessizce kabul ETMİYORUZ; None'a düşürüp uyarı
            # logluyoruz ki aşağı akışta (get_order_details) anlamsız bir
            # sorguya gidilmesin.
            logger.warning("Tanınmayan sipariş numarası biçimi, None'a düşürüldü: %r", v)
            return None
        return f"HK-{m.group(1)}"

    @model_validator(mode="after")
    def _enforce_department_matches_category(self) -> "ClassificationResult":
        expected = _CATEGORY_TO_DEPARTMENT.get(self.kategori)
        if expected and self.ilgili_birim.strip() != expected:
            logger.info(
                "İlgili birim '%s' -> kategoriyle tutarlı hale getirmek için "
                "'%s' olarak düzeltildi.", self.ilgili_birim, expected,
            )
            self.ilgili_birim = expected
        return self


# --------------------------------------------------------------------------- #
# 2) CEVAP TASLAĞI AGENT'I (RAG DESTEKLİ) — Pydantic çıktı şeması
# --------------------------------------------------------------------------- #

class DraftResponseResult(BaseModel):
    """Cevap Taslağı Agent'ının çıktısı."""

    musteriye_taslak: str = Field(
        ...,
        min_length=10,
        description=(
            "Müşteriye gönderilecek, empatik bir cümleyle başlayan, SADECE "
            "verilen politika pasajlarına dayanan cevap taslağı."
        ),
    )
    onerilen_tutar_tl: Optional[float] = Field(
        None,
        ge=0,
        description=(
            "Önerilen tazminat/iade tutarı (TL). Politika pasajında bu duruma "
            "karşılık gelen açık bir yüzde/tutar yoksa null bırak, TAHMİN ETME."
        ),
    )
    tutar_gerekcesi: str = Field(
        ...,
        description="Önerilen tutarın (veya tutar önerilmediyse bunun nedeninin) hangi politika maddesine dayandığının kısa açıklaması.",
    )
    kullanilan_politika_basligi: str = Field(
        ...,
        description="RAG'dan gelen, bu cevap için esas alınan politika bölümünün başlığı.",
    )
    insan_onayi_onerisi: bool = Field(
        ...,
        description=(
            "Modelin kendi önerisi: bu taslağın gönderilmeden önce insan "
            "onayından geçmesi gerektiğini düşünüyor mu? (Bilgi amaçlıdır; "
            "nihai karar ayrıca deterministik kurallarla çapraz kontrol edilir.)"
        ),
    )

    @field_validator("onerilen_tutar_tl")
    @classmethod
    def _round_amount(cls, v: Optional[float]) -> Optional[float]:
        return round(v, 2) if v is not None else v


# --------------------------------------------------------------------------- #
# LLM istemci soyutlaması (dependency injection)
# --------------------------------------------------------------------------- #
#
# Agent sınıfları SOMUT bir sağlayıcıya (Anthropic, OpenAI, yerel model...)
# değil, bu soyut arayüze bağımlıdır. Böylece:
#   (a) gerçek dağıtımda AnthropicLLMClient kullanılır,
#   (b) testte/CI'da -internet veya API anahtarı olmadan- FakeLLMClient
#       kullanılır, agent kodunun KENDİSİ hiç değişmeden.

T = TypeVar("T", bound=BaseModel)


class LLMClient(abc.ABC):
    @abc.abstractmethod
    def generate_structured(
        self,
        *,
        system: str,
        user: str,
        schema: Type[T],
        tool_name: str,
        tool_description: str,
    ) -> T:
        """`schema` ile tanımlı Pydantic modeline uyan, doğrulanmış bir
        nesne döndürür."""
        raise NotImplementedError


class AnthropicLLMClient(LLMClient):
    """GERÇEK dağıtımda kullanılacak istemci. Anthropic Messages API'sini,
    Pydantic şemasını bir "tool" (input_schema = schema.model_json_schema())
    olarak tanımlayıp `tool_choice` ile o aracı çağırmaya ZORLAYARAK
    yapılandırılmış çıktı üretir.

    Kurulum:
        export ANTHROPIC_API_KEY="sk-ant-..."
        pip install anthropic

    Doğrulama başarısız olursa (Pydantic ValidationError), modelin ÖNCEKİ
    çıktısını ve hatayı bir sonraki mesajda geri vererek kendi kendini
    düzeltmesi için `max_retries` kadar ek şans tanınır (agentic
    self-correction) — bu, körlemesine aynı isteği tekrarlamaktan çok daha
    etkilidir.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        max_retries: int = 2,
        max_tokens: int = 1024,
    ) -> None:
        try:
            import anthropic  # lazy import: paket kurulu değilse sadece bu sınıf KULLANILIRKEN patlasın
        except ImportError as exc:  # pragma: no cover
            raise LLMAgentError(
                "AnthropicLLMClient için 'anthropic' paketi gerekir: pip install anthropic"
            ) from exc

        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not resolved_key:
            raise MissingAPIKeyError(
                "ANTHROPIC_API_KEY ortam değişkeni bulunamadı. Gerçek bir LLM "
                "çağrısı yapmak için bu değişkeni ayarlayın ya da api_key "
                "parametresiyle doğrudan geçin."
            )

        self._client = anthropic.Anthropic(api_key=resolved_key)
        self._model = model or os.environ.get("HIZLIKARGO_ANTHROPIC_MODEL", "claude-sonnet-4-6")
        self._max_retries = max_retries
        self._max_tokens = max_tokens

    def generate_structured(
        self,
        *,
        system: str,
        user: str,
        schema: Type[T],
        tool_name: str,
        tool_description: str,
    ) -> T:
        tool_def = {
            "name": tool_name,
            "description": tool_description,
            "input_schema": schema.model_json_schema(),
        }
        messages: list[dict] = [{"role": "user", "content": user}]
        last_error: Optional[str] = None

        for attempt in range(1, self._max_retries + 2):
            response = self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=system,
                messages=messages,
                tools=[tool_def],
                tool_choice={"type": "tool", "name": tool_name},
            )
            tool_use = next((b for b in response.content if b.type == "tool_use"), None)
            if tool_use is None:
                last_error = "Modelden tool_use bloğu dönmedi (muhtemelen max_tokens yetersiz kaldı)."
                logger.warning("Deneme %d/%d: %s", attempt, self._max_retries + 1, last_error)
                continue
            try:
                return schema.model_validate(tool_use.input)
            except ValidationError as exc:
                last_error = str(exc)
                logger.warning(
                    "Deneme %d/%d: yapılandırılmış çıktı Pydantic doğrulamasından geçemedi: %s",
                    attempt, self._max_retries + 1, last_error,
                )
                messages = messages + [
                    {"role": "assistant", "content": response.content},
                    {
                        "role": "user",
                        "content": (
                            f"Önceki çıktın şema doğrulamasından geçemedi:\n{last_error}\n"
                            f"Lütfen '{tool_name}' aracını, HATAYI DÜZELTEREK tekrar çağır."
                        ),
                    },
                ]

        raise StructuredOutputError(
            f"{self._max_retries + 1} denemeden sonra geçerli yapılandırılmış çıktı "
            f"alınamadı. Son hata: {last_error}"
        )


class FakeLLMClient(LLMClient):
    """SADECE offline geliştirme/test için: gerçek bir ANTHROPIC_API_KEY
    olmadan agent orkestrasyonunu (prompt kurma, Pydantic doğrulama,
    tool_layer/policy_rag entegrasyonu, insana yönlendirme mantığı) uçtan
    uca doğrulamak amacıyla yazılmış, basit kural tabanlı bir sahte LLM
    istemcisidir.

    GERÇEK DAĞITIMDA KULLANILMAZ. Agent sınıflarının LLMClient arayüzüne
    bağımlı olup belirli bir sağlayıcıya kilitlenmediğinin de kanıtıdır:
    AnthropicLLMClient ile FakeLLMClient birbirinin yerine sorunsuz geçer.
    """

    def generate_structured(
        self,
        *,
        system: str,
        user: str,
        schema: Type[T],
        tool_name: str,
        tool_description: str,
    ) -> T:
        if schema is ClassificationResult:
            return self._fake_classification(user)  # type: ignore[return-value]
        if schema is DraftResponseResult:
            return self._fake_draft(user)  # type: ignore[return-value]
        raise LLMAgentError(f"FakeLLMClient bu şema için tanımlı değil: {schema}")

    @staticmethod
    def _fake_classification(user_text: str) -> ClassificationResult:
        text_l = user_text.lower()
        order_match = _ORDER_ID_PATTERN.search(user_text)
        siparis_no = f"HK-{order_match.group(1)}" if order_match else None

        if any(k in text_l for k in ["gecik", "gelmedi", "gelmiyor", "ulaşmadı", "kargo nerede", "yolda"]):
            kategori: KategoriLiteral = "Kargo/Teslimat"
        elif any(k in text_l for k in ["kırık", "hasar", "ezil", "çatlak", "iade", "beğenmedim", "geri gönder", "cayma"]):
            kategori = "Hasar/İade"
        elif any(k in text_l for k in ["ödeme", "çekil", "mükerrer", "fatura", "tahsilat", "iki kere", "iki kez"]):
            kategori = "Ödeme/Fatura"
        else:
            kategori = "Diğer"

        guven = 0.90 if siparis_no else 0.55
        return ClassificationResult(
            kategori=kategori,
            ilgili_birim=_CATEGORY_TO_DEPARTMENT[kategori],
            siparis_numarasi=siparis_no,
            guven_skoru=guven,
            kisa_gerekce="(FakeLLMClient) anahtar kelime eşleşmesine dayalı basit kural, gerçek LLM değildir.",
        )

    @staticmethod
    def _fake_draft(user_text: str) -> DraftResponseResult:
        amount_match = re.search(r"Sipariş Tutarı:\s*([\d.,]+)\s*TL", user_text)
        order_amount: Optional[float] = (
            float(amount_match.group(1).replace(",", ".")) if amount_match else None
        )
        gun_match = re.search(r"(\d+)\s*gün", user_text)
        gun = int(gun_match.group(1)) if gun_match else None
        title_match = re.search(r"\[(.+?)\s*\|", user_text)
        policy_title = title_match.group(1) if title_match else "İlgili politika maddesi"

        onerilen: Optional[float] = None
        if order_amount is not None:
            if "Hasar" in policy_title:
                onerilen = round(order_amount, 2)
            elif "Gecikme" in policy_title and gun:
                onerilen = round(min(order_amount * 0.05 * min(gun, 10), order_amount), 2)

        if onerilen is not None:
            tutar_cumlesi = f"{onerilen:.2f} TL tutarında bir tazminat/iade öneriyoruz"
        else:
            tutar_cumlesi = "talebinizi ilgili ekibimize ilettik"

        taslak = (
            "Sayın müşterimiz, yaşadığınız aksaklık için özür dileriz. "
            f"Durumunuzu inceledik; ilgili politika maddemize ({policy_title}) göre "
            f"{tutar_cumlesi}. Sürecin kesinleşmesi için ekibimiz en kısa "
            "sürede sizinle iletişime geçecektir."
        )

        return DraftResponseResult(
            musteriye_taslak=taslak,
            onerilen_tutar_tl=onerilen,
            tutar_gerekcesi=f"'{policy_title}' maddesindeki kural esas alınarak hesaplandı (FakeLLMClient basit kuralı).",
            kullanilan_politika_basligi=policy_title,
            insan_onayi_onerisi=bool(onerilen and onerilen > HUMAN_REVIEW_COMPENSATION_THRESHOLD_TL),
        )

class OllamaLLMClient(LLMClient):
    """Yerel Ollama modelleri (örn. qwen2.5:7b, llama3.1:8b) için istemci."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_sec: int = 120,
        max_retries: int = 2,
    ) -> None:
        self._model = model or os.environ.get("HIZLIKARGO_OLLAMA_MODEL", "qwen2.5:7b")
        self._base_url = (
            base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        ).rstrip("/")
        self._timeout_sec = timeout_sec
        self._max_retries = max_retries

    def generate_structured(
        self,
        *,
        system: str,
        user: str,
        schema: Type[T],
        tool_name: str,
        tool_description: str,
    ) -> T:
        import json as _json
        import urllib.request

        json_schema = schema.model_json_schema()
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"{user}\n\n"
                    f"Yanıtını SADECE şu JSON şemasına uygun bir nesne olarak ver:\n"
                    f"{_json.dumps(json_schema, ensure_ascii=False)}"
                ),
            },
        ]
        last_error: Optional[str] = None

        for attempt in range(1, self._max_retries + 2):
            payload = {
                "model": self._model,
                "messages": messages,
                "stream": False,
                "format": json_schema,
                "options": {"temperature": 0.0},
            }
            req = urllib.request.Request(
                f"{self._base_url}/api/chat",
                data=_json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:
                body = _json.loads(resp.read().decode("utf-8"))

            content = (body.get("message") or {}).get("content", "")
            try:
                parsed = _json.loads(content)
                return schema.model_validate(parsed)
            except (ValueError, ValidationError) as exc:
                last_error = str(exc)
                messages.extend([
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": f"JSON/şema hatası:\n{last_error}\nLütfen şemaya tam uyan JSON üret.",
                    },
                ])

        raise StructuredOutputError(
            f"Ollama ({self._model}) geçerli çıktı üretemedi. Son hata: {last_error}"
        )
# --------------------------------------------------------------------------- #
# Agent 1: Sınıflandırma ve Yönlendirme
# --------------------------------------------------------------------------- #

class ClassificationAgent:
    _SYSTEM_PROMPT = (
        "Sen HızlıKargo müşteri şikâyetlerini analiz eden bir sınıflandırma ve "
        "yönlendirme agent'ısın. Sana verilen şikâyet metnini oku ve sonucu "
        "SADECE verilen araç (tool) aracılığıyla, serbest metin yazmadan bildir.\n\n"
        "Kurallar:\n"
        "- Kategori kesinlikle şu dört değerden biri olmalı: 'Kargo/Teslimat', "
        "'Hasar/İade', 'Ödeme/Fatura', 'Diğer'.\n"
        "- İlgili Birim, kategoriyle tutarlı olmalı.\n"
        "- Sipariş Numarasını SADECE metinde açıkça geçiyorsa doldur; "
        "metinde yoksa UYDURMA, null bırak.\n"
        "- Güven Skorunu dürüstçe ver: metin belirsizse, birden fazla konuyu "
        "birden içeriyorsa veya sipariş bilgisi eksikse düşük bir skor (<0.6) "
        "ver; yüksek skor vermek için kendini zorlama.\n"
        "- Birden fazla talep veya niyet varsa (örn. hem gecikme hem hasar ya da "
        "çift ödeme), tespit_edilen_niyetler listesinde tümünü belirt ve "
        "kategori/belirsizlik durumunu dürüstçe yansıt."
    )

    def __init__(self, llm_client: LLMClient):
        self._llm = llm_client

    def classify(self, complaint_text: str) -> ClassificationResult:
        if not complaint_text or not complaint_text.strip():
            raise LLMAgentError("complaint_text boş olamaz.")

        result = self._llm.generate_structured(
            system=self._SYSTEM_PROMPT,
            user=f"ŞİKÂYET METNİ:\n{complaint_text.strip()}",
            schema=ClassificationResult,
            tool_name="sikayeti_siniflandir",
            tool_description=(
                "Bir müşteri şikâyetini kategori, ilgili birim, (varsa) "
                "sipariş numarası ve güven skoruyla sınıflandırır."
            ),
        )
        logger.info(
            "Sınıflandırma sonucu: kategori=%s | birim=%s | sipariş=%s | güven=%.2f",
            result.kategori, result.ilgili_birim, result.siparis_numarasi, result.guven_skoru,
        )
        return result


# --------------------------------------------------------------------------- #
# Agent 2: Cevap Taslağı (RAG Destekli)
# --------------------------------------------------------------------------- #

class DraftResponseAgent:
    _SYSTEM_PROMPT = (
        GROUNDED_SYSTEM_INSTRUCTIONS
        + "\nEk kurallar:\n"
        "- Yanıtın HER ZAMAN kısa, empatik bir cümleyle başlasın.\n"
        "- Sonucu SADECE verilen araç (tool) aracılığıyla bildir, serbest "
        "metin yazma.\n"
        "- onerilen_tutar_tl alanını SADECE politika pasajında bu duruma "
        "karşılık gelen açık bir yüzde/tutar/kural varsa doldur; yoksa null "
        "bırak ve bunu tutar_gerekcesi alanında belirt.\n"
    )

    def __init__(self, llm_client: LLMClient, rag: Optional[PolicyRAG] = None):
        self._llm = llm_client
        self._rag = rag or get_policy_rag()

    def generate_draft(
        self,
        complaint_text: str,
        *,
        order: Optional[OrderDetails] = None,
        top_k_policy_chunks: int = 2,
    ) -> tuple[DraftResponseResult, list[RetrievedChunk]]:
        if not complaint_text or not complaint_text.strip():
            raise LLMAgentError("complaint_text boş olamaz.")

        retrieved = self._rag.query(complaint_text, top_k=top_k_policy_chunks)
        user_prompt = self._build_user_prompt(complaint_text, order, retrieved)

        result = self._llm.generate_structured(
            system=self._SYSTEM_PROMPT,
            user=user_prompt,
            schema=DraftResponseResult,
            tool_name="cevap_taslagi_uret",
            tool_description=(
                "Şikâyet metni, sipariş detayı ve ilgili politika pasajlarını "
                "birleştirerek müşteriye gönderilecek cevap taslağını ve "
                "önerilen tazminat/iade tutarını üretir."
            ),
        )
        logger.info(
            "Cevap taslağı üretildi: önerilen_tutar=%s | insan_onayı_önerisi=%s | kullanılan_madde=%s",
            result.onerilen_tutar_tl, result.insan_onayi_onerisi, result.kullanilan_politika_basligi,
        )
        return result, retrieved

    @staticmethod
    def _build_user_prompt(
        complaint_text: str,
        order: Optional[OrderDetails],
        retrieved: list[RetrievedChunk],
    ) -> str:
        if order is not None:
            order_block = (
                f"Sipariş Numarası: {order.order_id}\n"
                f"Ürün: {order.product}\n"
                f"Sipariş Tutarı: {order.amount_tl:.2f} TL\n"
                f"Durum: {order.status}\n"
                f"Söz Verilen Teslim Tarihi: {order.promised_delivery_date}\n"
                f"Gerçek Teslim Tarihi: {order.actual_delivery_date or 'henüz teslim edilmedi'}\n"
                f"Kargo Firması: {order.courier}\n"
            )
        else:
            order_block = "Sipariş bilgisi bulunamadı veya şikâyette sipariş numarası belirtilmemiş."

        policy_block = "\n\n---\n\n".join(
            f"[{r.chunk.category} | benzerlik={r.score:.2f}]\n{r.chunk.text}" for r in retrieved
        ) or "(İlgili politika maddesi bulunamadı — bu durumda kural uydurma, insana yönlendir.)"

        return (
            f"ŞİKÂYET METNİ:\n{complaint_text.strip()}\n\n"
            f"SİPARİŞ DETAYI (araç katmanından, get_order_details):\n{order_block}\n\n"
            f"İLGİLİ POLİTİKA MADDELERİ (RAG'dan, en alakalı {len(retrieved)} pasaj):\n{policy_block}\n\n"
            "Yukarıdaki bilgileri birleştirerek cevap taslağını ve önerilen "
            "tutarı 'cevap_taslagi_uret' aracıyla bildir."
        )


# --------------------------------------------------------------------------- #
# Uçtan uca orkestrasyon: sınıflandır -> sipariş sorgula -> RAG ile taslak
# üret -> insan onayı gerekip gerekmediğine deterministik karar ver -> ticket aç
# --------------------------------------------------------------------------- #

# Politika/RAG'in kullandığı ince-taneli kategoriler (Gecikme, Hasar, İade,
# Çift Ödeme, Genel) ile bu agent'ın ürettiği GENİŞ kategoriler
# (Kargo/Teslimat, Hasar/İade, Ödeme/Fatura, Diğer) BİREBİR eşleşmez: "Hasar/
# İade" tek başına "bu bir hasar mı yoksa iade mi, iade HER ZAMAN insana
# gider ama hasar sadece 500 TL üstünde gider" sorusunu cevaplayamaz. Bu
# yüzden "her zaman insana git" kuralını geniş sınıflandırma kategorisi
# yerine, RAG'in getirdiği EN İLGİLİ (ince taneli) politika chunk'ının
# kategorisine göre uyguluyoruz — bu iki taksonominin kasıtlı ve açıkça
# belgelenmiş bir uzlaştırmasıdır.
_ALWAYS_HUMAN_POLICY_CATEGORIES = {"İade", "Çift Ödeme"}
_ALWAYS_HUMAN_MIN_SIMILARITY = 0.15


def determine_human_review(
    *,
    classification: ClassificationResult,
    draft: DraftResponseResult,
    retrieved: list[RetrievedChunk],
    confidence_threshold: float = 0.70,
) -> tuple[bool, Optional[str]]:
    """İnsan onayına gidip gitmeyeceğine dair NİHAİ kararı verir.

    KRİTİK TASARIM İLKESİ: draft.insan_onayi_onerisi (modelin kendi önerisi)
    sadece BİLGİ amaçlıdır, bağlayıcı DEĞİLDİR. Finansal/politik açıdan
    kritik bu kararı asla sadece modelin kendi beyanına bırakmıyoruz —
    aşağıdaki üç kontrol tamamen deterministiktir ve kodun dışına
    (prompt'a) taşınmamıştır.
    """
    if classification.guven_skoru < confidence_threshold:
        return True, (
            f"Sınıflandırma güven skoru {classification.guven_skoru:.2f}, "
            f"eşik {confidence_threshold:.2f} altında."
        )

    if draft.onerilen_tutar_tl is not None and draft.onerilen_tutar_tl > HUMAN_REVIEW_COMPENSATION_THRESHOLD_TL:
        return True, (
            f"Önerilen tutar {draft.onerilen_tutar_tl:.2f} TL, "
            f"{HUMAN_REVIEW_COMPENSATION_THRESHOLD_TL:.0f} TL eşiğini aşıyor."
        )

    if retrieved:
        top = retrieved[0]
        if top.chunk.category in _ALWAYS_HUMAN_POLICY_CATEGORIES and top.score > _ALWAYS_HUMAN_MIN_SIMILARITY:
            return True, (
                f"En ilgili politika maddesi '{top.chunk.category}' kategorisinde; "
                "bu kategori, tutardan bağımsız olarak politika gereği her zaman "
                "insan onayı gerektirir."
            )

    return False, None


@dataclass
class ComplaintProcessingResult:
    ticket_id: str
    classification: ClassificationResult
    draft: DraftResponseResult
    retrieved_policy: list[RetrievedChunk]
    order: Optional[OrderDetails]
    routed_to_human: bool
    routing_reason: Optional[str]


def process_complaint(
    complaint_text: str,
    customer_id: str,
    llm_client: LLMClient,
    *,
    orders_json_path: Optional[Path | str] = None,
    tickets_db_path: Optional[Path | str] = None,
    rag: Optional[PolicyRAG] = None,
) -> ComplaintProcessingResult:
    """İki agent'ı ve önceki teslimatlardaki araç katmanını (tool_layer,
    policy_rag) tek bir uçtan uca akışta birleştirir — proje raporundaki
    "Örnek Akış" bölümünün kod karşılığıdır."""

    classification_agent = ClassificationAgent(llm_client)
    draft_agent = DraftResponseAgent(llm_client, rag=rag)

    classification = classification_agent.classify(complaint_text)

    order: Optional[OrderDetails] = None
    if classification.siparis_numarasi:
        try:
            kwargs = {"orders_json_path": orders_json_path} if orders_json_path else {}
            order = get_order_details(classification.siparis_numarasi, **kwargs)
        except OrderNotFoundError:
            logger.warning(
                "Sınıflandırma agent'ının bulduğu '%s' sipariş numarası "
                "veritabanında yok; siparişsiz devam ediliyor.",
                classification.siparis_numarasi,
            )
        except ToolLayerError as exc:
            logger.error("Sipariş sorgulanırken beklenmeyen hata: %s", exc)

    draft, retrieved = draft_agent.generate_draft(complaint_text, order=order)

    route_to_human, reason = determine_human_review(
        classification=classification, draft=draft, retrieved=retrieved,
    )
    if draft.insan_onayi_onerisi != route_to_human:
        logger.info(
            "Not: LLM'in insan onayı önerisi (%s) ile deterministik kuralın "
            "sonucu (%s) farklı; NİHAİ KARAR deterministik kuraldır.",
            draft.insan_onayi_onerisi, route_to_human,
        )

    ticket_kwargs = {"tickets_db_path": tickets_db_path} if tickets_db_path else {}
    ticket_id = create_support_ticket(
        customer_id=customer_id,
        category=classification.kategori,
        priority="Yüksek" if route_to_human else "Orta",
        draft_response=draft.musteriye_taslak,
        status="Açık",
        order_id=classification.siparis_numarasi,
        compensation_amount_tl=draft.onerilen_tutar_tl,
        **ticket_kwargs,
    )

    if route_to_human:
        flag_for_human_review(ticket_id, reason or "Belirtilmeyen bir nedenle insan onayına alındı.", **ticket_kwargs)

    return ComplaintProcessingResult(
        ticket_id=ticket_id,
        classification=classification,
        draft=draft,
        retrieved_policy=retrieved,
        order=order,
        routed_to_human=route_to_human,
        routing_reason=reason,
    )


# --------------------------------------------------------------------------- #
# Kendi kendini test (self-test) — `python llm_agents.py`
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import json as _json
    import sys
    import tempfile

    logger.info("Self-test başlıyor (FakeLLMClient ile, gerçek API çağrısı YOK)...")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # Senaryo verisi: kullanıcının örneğiyle birebir uyumlu (sipariş
        # tutarı 750 TL) bir gecikme şikâyeti + ayrıca bir hasar şikâyeti
        # (insana düşen yüksek tutarlı senaryoyu da göstermek için).
        demo_orders = {
            "siparisler": [
                {
                    "siparis_no": "HK-100777",
                    "musteri_adi": "Test Müşteri 1",
                    "urun": "Bluetooth Hoparlör",
                    "tutar_tl": 750.0,
                    "siparis_tarihi": "2026-12-01",
                    "soz_verilen_teslim_tarihi": "2026-12-05",
                    "gercek_teslim_tarihi": "2026-12-10",
                    "durum": "Gecikti - Teslim Edildi",
                    "kargo_firmasi": "HızlıKargo Lojistik",
                    "takip_no": "HKT-99001",
                    "cikis_sehri": "İstanbul",
                    "varis_sehri": "Ankara",
                    "odeme_yontemi": "Kredi Kartı",
                    "odeme_tekrari": False,
                    "notlar": "",
                },
                {
                    "siparis_no": "HK-100888",
                    "musteri_adi": "Test Müşteri 2",
                    "urun": "Akıllı Saat",
                    "tutar_tl": 3200.0,
                    "siparis_tarihi": "2026-12-02",
                    "soz_verilen_teslim_tarihi": "2026-12-06",
                    "gercek_teslim_tarihi": "2026-12-06",
                    "durum": "Teslim Edildi - Hasarlı",
                    "kargo_firmasi": "Anadolu Kargo",
                    "takip_no": "HKT-99002",
                    "cikis_sehri": "İzmir",
                    "varis_sehri": "Bursa",
                    "odeme_yontemi": "Kredi Kartı",
                    "odeme_tekrari": False,
                    "notlar": "",
                },
            ]
        }
        orders_path = tmp_path / "demo_orders.json"
        orders_path.write_text(_json.dumps(demo_orders, ensure_ascii=False), encoding="utf-8")
        tickets_path = tmp_path / "demo_tickets.db"

        llm = FakeLLMClient()
        all_ok = True

        # --- Senaryo 1: orta düzey gecikme, tutar eşiğin altında -> OTOMATİK ---
        print("\n=== SENARYO 1: Gecikme (750 TL sipariş, 5 gün gecikme) ===")
        complaint_1 = (
            "Merhaba, HK-100777 numaralı siparişim 5 gündür gelmedi, sözü "
            "verilen teslim tarihi çoktan geçti. Ne zaman gelecek?"
        )
        result_1 = process_complaint(
            complaint_1, customer_id="MUS-TEST-01", llm_client=llm,
            orders_json_path=orders_path, tickets_db_path=tickets_path,
        )
        print("Sınıflandırma:", result_1.classification.model_dump())
        print("Sipariş tutarı:", result_1.order.amount_tl if result_1.order else None)
        print("Cevap taslağı:", result_1.draft.musteriye_taslak)
        print("Önerilen tutar:", result_1.draft.onerilen_tutar_tl)
        print("İnsana yönlendirildi mi:", result_1.routed_to_human, "| neden:", result_1.routing_reason)
        ticket_1 = get_support_ticket(result_1.ticket_id, tickets_db_path=tickets_path)
        print("Ticket durumu:", ticket_1.status)

        if result_1.classification.kategori != "Kargo/Teslimat":
            all_ok = False
            print("!! BEKLENMEDİK: kategori 'Kargo/Teslimat' olmalıydı.")
        if result_1.classification.siparis_numarasi != "HK-100777":
            all_ok = False
            print("!! BEKLENMEDİK: sipariş numarası doğru çıkarılamadı.")
        if result_1.order is None or result_1.order.amount_tl != 750.0:
            all_ok = False
            print("!! BEKLENMEDİK: sipariş detayı (750 TL) doğru çekilemedi.")
        if result_1.routed_to_human:
            all_ok = False
            print("!! BEKLENMEDİK: bu senaryo otomatik kalmalıydı (tutar eşik altı).")
        if ticket_1.status != "Açık":
            all_ok = False
            print("!! BEKLENMEDİK: ticket durumu 'Açık' olmalıydı.")

        # --- Senaryo 2: yüksek tutarlı hasar -> İNSAN ONAYINA DÜŞMELİ ---
        print("\n=== SENARYO 2: Hasar (3200 TL sipariş, ürün kırık geldi) ===")
        complaint_2 = (
            "HK-100888 numaralı siparişimde ürün tamamen kırık geldi, kutusu "
            "da ezilmişti. Bu kabul edilemez, tazminat istiyorum."
        )
        result_2 = process_complaint(
            complaint_2, customer_id="MUS-TEST-02", llm_client=llm,
            orders_json_path=orders_path, tickets_db_path=tickets_path,
        )
        print("Sınıflandırma:", result_2.classification.model_dump())
        print("Cevap taslağı:", result_2.draft.musteriye_taslak)
        print("Önerilen tutar:", result_2.draft.onerilen_tutar_tl)
        print("İnsana yönlendirildi mi:", result_2.routed_to_human, "| neden:", result_2.routing_reason)
        ticket_2 = get_support_ticket(result_2.ticket_id, tickets_db_path=tickets_path)
        print("Ticket durumu:", ticket_2.status, "| öncelik:", ticket_2.priority)

        if result_2.classification.kategori != "Hasar/İade":
            all_ok = False
            print("!! BEKLENMEDİK: kategori 'Hasar/İade' olmalıydı.")
        if not result_2.routed_to_human:
            all_ok = False
            print("!! BEKLENMEDİK: 3200 TL'lik hasar insana düşmeliydi.")
        if ticket_2.status != "Onay Bekliyor":
            all_ok = False
            print("!! BEKLENMEDİK: ticket durumu 'Onay Bekliyor' olmalıydı.")

        # --- Pydantic doğrulamasının gerçekten çalıştığını kanıtla ---
        print("\n=== Pydantic doğrulama kontrolü (kasıtlı geçersiz veri) ===")
        try:
            ClassificationResult(
                kategori="Kargo/Teslimat",
                ilgili_birim="Lojistik ve Teslimat Birimi",
                siparis_numarasi=None,
                guven_skoru=1.4,  # aralık dışı -> hata beklenir
            )
            all_ok = False
            print("!! BEKLENMEDİK: aralık dışı güven skoru kabul edildi.")
        except ValidationError:
            print("OK: aralık dışı güven_skoru (1.4) doğru şekilde reddedildi.")

        print("\n" + ("TÜM TESTLER BAŞARILI ✅" if all_ok else "BAZI TESTLER BAŞARISIZ ❌"))
        if not all_ok:
            sys.exit(1)
