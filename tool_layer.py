"""
tool_layer.py
==============

HızlıKargo Müşteri Şikâyet Analiz ve Yönlendirme Sistemi — Araç Katmanı (Tool Layer)

Bu modül, projedeki "Araç Katmanı (API / MCP)" bileşeninin mock (sahte) Python
karşılığıdır. Agent'lar ve workflow katmanı, dış dünyayla (sipariş veritabanı ve
ticket kayıt sistemi) SADECE bu fonksiyonlar üzerinden konuşur — LLM'in veya
workflow kodunun hiçbir yerde doğrudan dosya/DB erişimi olmamalıdır. Bu ayrım,
yarın gerçek bir API'ye (örn. şirketin sipariş yönetim sistemi, gerçek bir CRM)
geçildiğinde sadece bu dosyanın değişmesini, agent/workflow kodunun hiç
değişmemesini sağlar.

Tasarım kararları (neden böyle yazıldı):
-----------------------------------------
1. Sipariş verisi (orders) salt-okunurdur ve JSON dosyasından okunur: gerçek
   hayatta bu bir sipariş yönetim sisteminin REST/GraphQL API'si olurdu; mock
   aşamada dosya okumak yeterli ve basittir.
2. Ticket (destek kaydı) verisi SQLite'ta tutulur, düz JSON dosyasında değil:
   - create_support_ticket + flag_for_human_review aynı kaydı farklı anlarda
     günceller; bunu düz bir JSON dosyasında yapmak "oku -> belleğe al ->
     değiştir -> tekrar yaz" gerektirir ve iki agent aynı anda yazarsa veri
     kaybına (lost update) açıktır.
   - SQLite, tek dosyalık olmasına rağmen ACID garantisi ve satır bazlı
     UPDATE sağlar; bu ölçekte (mock/demo) ekstra bir servis kurmaya gerek
     bırakmadan doğru yarışma koşulu (race condition) davranışını verir.
   - export_tickets_to_json() fonksiyonuyla, istenirse insanların kolay
     okuyabileceği bir JSON dökümü de üretilebilir (rapor/debug amaçlı).
3. Tüm fonksiyonlar tip ipuçlu (type hints), hataları sessizce yutmak yerine
   anlamlı custom exception'larla veya açık dönüş değerleriyle raporlar, ve
   `logging` ile izlenebilirlik sağlar (prod'da buraya bir log toplayıcı
   -ELK, CloudWatch- bağlanabilir).
4. Para tutarları `float` değil `Decimal` ile değil ama en azından `round(…, 2)`
   ile tutarlı şekilde ele alınır; gerçek bir ödeme sisteminde Decimal/kuruş
   bazlı int kullanılması tavsiye edilir — burada okunabilirlik için float
   bırakıldı, ancak bu bir teknik borç olarak NOT edildi.

Bağımlılıklar: sadece Python standart kütüphanesi (json, sqlite3, pathlib,
dataclasses, logging, datetime, uuid). Harici paket gerekmez.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal, Optional

# --------------------------------------------------------------------------- #
# Yapılandırma
# --------------------------------------------------------------------------- #

# Bu modülün bulunduğu dizine göre varsayılan yollar. Gerçek bir dağıtımda bu
# yollar ortam değişkenlerinden (os.environ) okunur; mock aşamada sabit
# bırakıldı ama fonksiyonlara parametre olarak override edilebilir.
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ORDERS_JSON_PATH = BASE_DIR / "hizlikargo_siparis_veritabani.json"
DEFAULT_TICKETS_DB_PATH = BASE_DIR / "hizlikargo_tickets.db"

# Politika dokümanındaki (Bölüm 7) sabit: bu tutarın üzerindeki her tazminat
# kararı zorunlu olarak insana gider. Tek bir yerde tanımlanır ki agent/workflow
# kodu bunu import edip tekrar tekrar elle yazmasın (magic number'dan kaçınma).
HUMAN_REVIEW_COMPENSATION_THRESHOLD_TL: float = 500.0

logger = logging.getLogger("hizlikargo.tool_layer")
if not logger.handlers:
    # Kütüphane kodu kendi handler'ını kurmaz prensibi gereği, sadece modül
    # tek başına çalıştırıldığında (python tool_layer.py) basit bir konsol
    # handler'ı ekliyoruz. Uygulamaya entegre edildiğinde ana uygulamanın
    # logging konfigürasyonu geçerli olur.
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    )
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


# --------------------------------------------------------------------------- #
# Hata tipleri
# --------------------------------------------------------------------------- #

class ToolLayerError(Exception):
    """Bu modüldeki tüm özel hataların ortak atasıdır (agent kodu tek bir
    except ToolLayerError ile hepsini yakalayabilir)."""


class OrderNotFoundError(ToolLayerError):
    """Verilen sipariş numarası veritabanında bulunamadığında fırlatılır."""


class TicketNotFoundError(ToolLayerError):
    """Verilen ticket_id ile bir destek kaydı bulunamadığında fırlatılır."""


class InvalidInputError(ToolLayerError):
    """Fonksiyona geçersiz/boş bir parametre geldiğinde fırlatılır. Bir LLM
    agent'ının ürettiği serbest metin girdilerin (ör. boş string, None) veri
    katmanına sessizce sızmasını engellemek için bilinçli olarak sıkı
    doğrulama yapılır."""


# --------------------------------------------------------------------------- #
# Veri sözleşmeleri (dataclass) — fonksiyonların döndürdüğü yapılar
# --------------------------------------------------------------------------- #

PriorityLiteral = Literal["Düşük", "Orta", "Yüksek", "Acil"]
StatusLiteral = Literal["Açık", "İşlemde", "Onay Bekliyor", "Çözüldü", "Kapatıldı"]


@dataclass(frozen=True)
class OrderDetails:
    """get_order_details'in döndürdüğü, agent'ın ihtiyaç duyacağı alanlarla
    sınırlandırılmış sipariş görünümü. JSON dosyasındaki ham alan adları
    yerine agent/workflow katmanının kullanacağı sabit bir sözleşme sunar —
    yarın veri kaynağı değişse bile bu sözleşme (ve onu tüketen agent kodu)
    aynı kalabilir."""

    order_id: str
    customer_name: str
    product: str
    amount_tl: float
    order_date: str
    promised_delivery_date: str
    actual_delivery_date: Optional[str]
    status: str
    courier: str
    tracking_number: str
    origin_city: str
    destination_city: str
    payment_method: str
    duplicate_payment_flag: bool
    notes: str

    def is_delayed(self) -> bool:
        """Söz verilen teslim tarihi geçtiği halde teslim edilmemiş ya da
        gecikmeli teslim edilmiş siparişler için True döner."""
        return "Gecikti" in self.status or "Kayıp" in self.status

    def is_damaged(self) -> bool:
        return "Hasarlı" in self.status


@dataclass
class SupportTicket:
    """create_support_ticket / flag_for_human_review tarafından
    okunan-yazılan destek kaydının tam görünümü."""

    ticket_id: str
    customer_id: str
    category: str
    priority: str
    complaint_text: Optional[str]
    draft_response: str
    status: str
    compensation_amount_tl: Optional[float]
    order_id: Optional[str]
    review_reason: Optional[str]
    final_response: Optional[str]
    operator_decision: Optional[str]
    resolved_by: Optional[str]
    resolved_at: Optional[str]
    created_at: str
    updated_at: str


# --------------------------------------------------------------------------- #
# 1) get_order_details — sipariş ve kargo durumunu JSON'dan çeker
# --------------------------------------------------------------------------- #

def _load_orders_raw(orders_json_path: Path) -> list[dict[str, Any]]:
    if not orders_json_path.exists():
        raise ToolLayerError(
            f"Sipariş veritabanı dosyası bulunamadı: {orders_json_path}. "
            "Dosyanın bu modülle aynı dizinde olduğundan veya doğru path "
            "verildiğinden emin olun."
        )
    try:
        with orders_json_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ToolLayerError(
            f"Sipariş veritabanı dosyası geçerli JSON değil: {orders_json_path}"
        ) from exc
    return data.get("siparisler", [])


def get_order_details(
    order_id: str,
    *,
    orders_json_path: Path | str = DEFAULT_ORDERS_JSON_PATH,
) -> OrderDetails:
    """Verilen sipariş numarasının güncel sipariş ve kargo durumunu döndürür.

    Agent'lar bu fonksiyonu, bir şikâyette geçen sipariş numarasını doğrulamak,
    gerçek teslim/gecikme/hasar durumunu teyit etmek ve cevap taslağına somut
    bilgi (ör. "siparişiniz 7 gün gecikmeyle 23 Kasım'da teslim edildi")
    koymak için çağırır.

    Parametreler
    ------------
    order_id:
        HızlıKargo sipariş numarası, örn. "HK-100245". Büyük/küçük harf ve
        baştaki/sondaki boşluklara karşı toleranslıdır.
    orders_json_path:
        Sipariş veritabanı JSON dosyasının yolu. Testlerde veya farklı bir
        ortamda farklı bir dosya vermek için override edilebilir.

    Döner
    -----
    OrderDetails
        Sipariş bulunduğunda dolu bir OrderDetails nesnesi.

    Hatalar
    -------
    InvalidInputError
        order_id boş/None ise.
    OrderNotFoundError
        Böyle bir sipariş numarası veritabanında yoksa. Agent bu durumda
        müşteriye "sipariş numaranızı kontrol eder misiniz?" diye dönmelidir;
        hatayı yutup sessizce None döndürmek, agent'ın yanlış sipariş
        üzerinden yanıt üretmesine (hallucination) yol açabileceğinden
        BİLİNÇLİ OLARAK tercih edilmedi.
    """
    if not order_id or not str(order_id).strip():
        raise InvalidInputError("order_id boş olamaz.")

    order_id_norm = str(order_id).strip().upper()
    orders = _load_orders_raw(Path(orders_json_path))

    for o in orders:
        if str(o.get("siparis_no", "")).strip().upper() == order_id_norm:
            logger.info("Sipariş bulundu: %s (durum=%s)", order_id_norm, o.get("durum"))
            return OrderDetails(
                order_id=o.get("siparis_no", order_id_norm),
                customer_name=o.get("musteri_adi", ""),
                product=o.get("urun", ""),
                amount_tl=float(o.get("tutar_tl", 0.0)),
                order_date=o.get("siparis_tarihi", ""),
                promised_delivery_date=o.get("soz_verilen_teslim_tarihi", ""),
                actual_delivery_date=o.get("gercek_teslim_tarihi"),
                status=o.get("durum", ""),
                courier=o.get("kargo_firmasi", ""),
                tracking_number=o.get("takip_no", ""),
                origin_city=o.get("cikis_sehri", ""),
                destination_city=o.get("varis_sehri", ""),
                payment_method=o.get("odeme_yontemi", ""),
                duplicate_payment_flag=bool(o.get("odeme_tekrari", False)),
                notes=o.get("notlar", ""),
            )

    logger.warning("Sipariş bulunamadı: %s", order_id_norm)
    raise OrderNotFoundError(f"'{order_id}' numaralı sipariş bulunamadı.")


# --------------------------------------------------------------------------- #
# SQLite yardımcıları (ticket depolama)
# --------------------------------------------------------------------------- #

_SCHEMA = """
CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id              TEXT PRIMARY KEY,
    customer_id            TEXT NOT NULL,
    order_id               TEXT,
    category               TEXT NOT NULL,
    priority               TEXT NOT NULL,
    complaint_text         TEXT,
    draft_response         TEXT NOT NULL,
    status                 TEXT NOT NULL,
    compensation_amount_tl REAL,
    review_reason          TEXT,
    final_response         TEXT,
    operator_decision      TEXT,
    resolved_by            TEXT,
    resolved_at            TEXT,
    created_at             TEXT NOT NULL,
    updated_at             TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tickets_status ON support_tickets(status);
CREATE INDEX IF NOT EXISTS idx_tickets_customer ON support_tickets(customer_id);
"""


def _ensure_schema_migrations(conn: sqlite3.Connection) -> None:
    """`_SCHEMA`'ya sonradan eklenen sütunları, bu dosyanın İLK sürümüyle
    açılmış ve hâlâ diskte duran eski bir ticket veritabanında da güvenle
    ekler. SQLite'ta "ADD COLUMN IF NOT EXISTS" olmadığından, sütun zaten
    varsa `sqlite3.OperationalError` fırlatan ALTER TABLE'ı yutarak basit bir
    ileri-uyumlu migrasyon uyguluyoruz. Taze bir veritabanında bu no-op'tur
    (sütunlar zaten CREATE TABLE ile gelir)."""
    migrations = [
        "ALTER TABLE support_tickets ADD COLUMN final_response TEXT",
        "ALTER TABLE support_tickets ADD COLUMN operator_decision TEXT",
        "ALTER TABLE support_tickets ADD COLUMN resolved_by TEXT",
        "ALTER TABLE support_tickets ADD COLUMN resolved_at TEXT",
        "ALTER TABLE support_tickets ADD COLUMN complaint_text TEXT",
    ]
    for stmt in migrations:
        try:
            conn.execute(stmt)
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                raise


@contextmanager
def _db_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Her çağrıda kısa ömürlü bir bağlantı açıp kapatır (mock/demo ölçeğinde
    connection pool'a gerek yok, ama context manager kullanmak bağlantının
    her koşulda -exception dahil- kapanmasını garanti eder)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(_SCHEMA)
        _ensure_schema_migrations(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _row_to_ticket(row: sqlite3.Row) -> SupportTicket:
    return SupportTicket(
        ticket_id=row["ticket_id"],
        customer_id=row["customer_id"],
        category=row["category"],
        priority=row["priority"],
        complaint_text=row["complaint_text"],
        draft_response=row["draft_response"],
        status=row["status"],
        compensation_amount_tl=row["compensation_amount_tl"],
        order_id=row["order_id"],
        review_reason=row["review_reason"],
        final_response=row["final_response"],
        operator_decision=row["operator_decision"],
        resolved_by=row["resolved_by"],
        resolved_at=row["resolved_at"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


# --------------------------------------------------------------------------- #
# 2) create_support_ticket — şikâyeti ve taslağı kalıcı hale getirir
# --------------------------------------------------------------------------- #

_VALID_PRIORITIES = {"Düşük", "Orta", "Yüksek", "Acil"}
_VALID_STATUSES = {"Açık", "İşlemde", "Onay Bekliyor", "Çözüldü", "Kapatıldı"}


def create_support_ticket(
    customer_id: str,
    category: str,
    priority: str,
    draft_response: str,
    status: str = "Açık",
    *,
    complaint_text: Optional[str] = None,
    order_id: Optional[str] = None,
    compensation_amount_tl: Optional[float] = None,
    tickets_db_path: Path | str = DEFAULT_TICKETS_DB_PATH,
) -> str:
    """Bir şikâyeti ve agent'ın ürettiği cevap taslağını kalıcı bir destek
    kaydı (ticket) olarak saklar.

    Bu fonksiyon workflow katmanının "kayıt (ticket) açma" adımının
    karşılığıdır (bkz. proje raporu, Workflow Katmanı). Sınıflandırma ve RAG
    agent'ları işini bitirdikten sonra, insana gidecek ya da doğrudan
    müşteriye iletilecek her şikâyet için TEK bir ticket açılır; sonraki
    aşamalar (insan onayı, kapanış) aynı ticket_id üzerinden bu kaydı
    günceller (flag_for_human_review bunun bir örneğidir).

    Parametreler
    ------------
    customer_id:
        Şikâyet sahibini tekil tanımlayan kimlik (müşteri no, telefon, e-posta
        vb. — bu mock katmanda biçimi zorlanmaz, boş olmaması yeterlidir).
    category:
        Sınıflandırma agent'ının çıktısı: "Gecikme", "Hasar", "İade",
        "Çift Ödeme", "Çoklu Niyet" veya "Belirsiz" (test veri setindeki
        etiketlerle birebir uyumlu, ama burada serbest metin olarak kabul
        edilir ki yeni kategoriler eklenince bu fonksiyon değişmesin).
    priority:
        "Düşük" | "Orta" | "Yüksek" | "Acil". Geçersiz bir değer verilirse
        hata fırlatmak yerine uyarı loglanıp "Orta"ya düşülür — çünkü bir LLM
        agent'ının ürettiği serbest metin burada küçük bir format sapmasıyla
        gelebilir ve tüm workflow'u bu yüzden durdurmak istemeyiz; buna
        karşılık tamamen boş/None bir değeri SESSİZCE kabul ETMEYİZ (açıkça
        InvalidInputError fırlatılır), çünkü o veri eksikliğine işaret eder.
    complaint_text:
        (opsiyonel ama ÖNERİLİR) Müşterinin orijinal şikâyet metni. Bir
        yönetici panelinde operatörün "bu ticket ne hakkında" sorusunu
        taslak cevaba bakarak değil, müşterinin KENDİ ifadesini okuyarak
        cevaplayabilmesi için saklanır.
    draft_response:
        RAG destekli cevap taslağı agent'ının ürettiği, müşteriye gönderilmesi
        planlanan (ama henüz gönderilmemiş) metin.
    status:
        Başlangıç durumu; varsayılan "Açık". "Onay Bekliyor" durumuna
        genellikle doğrudan burada değil, flag_for_human_review() ile
        geçilir (tek sorumluluk ilkesi: ticket açma ile insana aktarma ayrı
        iki iş adımıdır ve ayrı ayrı loglanabilmelidir).
    order_id:
        (opsiyonel) İlişkili sipariş numarası — verilirse get_order_details
        ile çapraz sorgulama / raporlama kolaylaşır.
    compensation_amount_tl:
        (opsiyonel) Hesaplanan tazminat/iade tutarı. flag_for_human_review
        çağrılırken tutar eşiği kontrolü burada saklanan değer üzerinden de
        yapılabilir.
    tickets_db_path:
        SQLite dosyasının yolu (test ortamında override edilir).

    Döner
    -----
    str
        Yeni oluşturulan ticket'ın kimliği (ör. "TCK-3F9A1B2C"). Agent/workflow
        bu kimliği sonraki adımlarda (flag_for_human_review, durum sorgulama)
        kullanmak üzere saklamalıdır.

    Hatalar
    -------
    InvalidInputError
        customer_id, category veya draft_response boşsa.
    """
    if not customer_id or not str(customer_id).strip():
        raise InvalidInputError("customer_id boş olamaz.")
    if not category or not str(category).strip():
        raise InvalidInputError("category boş olamaz.")
    if not draft_response or not str(draft_response).strip():
        raise InvalidInputError("draft_response boş olamaz.")

    priority_norm = priority if priority in _VALID_PRIORITIES else "Orta"
    if priority not in _VALID_PRIORITIES:
        logger.warning(
            "Geçersiz priority '%s' alındı, 'Orta' olarak varsayıldı.", priority
        )

    status_norm = status if status in _VALID_STATUSES else "Açık"
    if status not in _VALID_STATUSES:
        logger.warning("Geçersiz status '%s' alındı, 'Açık' olarak varsayıldı.", status)

    ticket_id = f"TCK-{uuid.uuid4().hex[:8].upper()}"
    now = _now_iso()

    with _db_connection(Path(tickets_db_path)) as conn:
        conn.execute(
            """
            INSERT INTO support_tickets (
                ticket_id, customer_id, order_id, category, priority,
                complaint_text, draft_response, status, compensation_amount_tl,
                review_reason, final_response, operator_decision,
                resolved_by, resolved_at, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_id,
                str(customer_id).strip(),
                str(order_id).strip() if order_id else None,
                str(category).strip(),
                priority_norm,
                str(complaint_text).strip() if complaint_text else None,
                str(draft_response).strip(),
                status_norm,
                compensation_amount_tl,
                None,
                None,
                None,
                None,
                None,
                now,
                now,
            ),
        )

    logger.info(
        "Ticket oluşturuldu: %s (müşteri=%s, kategori=%s, öncelik=%s, durum=%s)",
        ticket_id, customer_id, category, priority_norm, status_norm,
    )
    return ticket_id


def get_support_ticket(
    ticket_id: str,
    *,
    tickets_db_path: Path | str = DEFAULT_TICKETS_DB_PATH,
) -> SupportTicket:
    """Tek bir ticket'ın güncel halini döndürür (flag_for_human_review'un
    etkisini doğrulamak veya bir raporlama ekranı beslemek için kullanılır)."""
    if not ticket_id or not str(ticket_id).strip():
        raise InvalidInputError("ticket_id boş olamaz.")

    with _db_connection(Path(tickets_db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM support_tickets WHERE ticket_id = ?",
            (str(ticket_id).strip(),),
        ).fetchone()

    if row is None:
        raise TicketNotFoundError(f"'{ticket_id}' kimlikli ticket bulunamadı.")
    return _row_to_ticket(row)


def list_support_tickets(
    *,
    status: Optional[str] = None,
    tickets_db_path: Path | str = DEFAULT_TICKETS_DB_PATH,
) -> list[SupportTicket]:
    """Opsiyonel olarak duruma göre filtrelenmiş ticket listesi döndürür.
    Örn. günlük rapor workflow'u list_support_tickets(status="Onay Bekliyor")
    çağırarak insan onayı bekleyen kuyruğu çekebilir."""
    with _db_connection(Path(tickets_db_path)) as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM support_tickets WHERE status = ? ORDER BY created_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM support_tickets ORDER BY created_at DESC"
            ).fetchall()
    return [_row_to_ticket(r) for r in rows]


# --------------------------------------------------------------------------- #
# GÜNLÜK RAPOR — "Workflow Katmanı: günlük rapor üretimi" bileşeninin karşılığı
# --------------------------------------------------------------------------- #

@dataclass
class DailyReport:
    tarih: str
    toplam_sikayet: int
    kategori_dagilimi: dict[str, int]
    durum_dagilimi: dict[str, int]
    toplam_onerilen_tazminat_tl: float
    ortalama_onerilen_tazminat_tl: float
    insan_onayina_giden_sayisi: int
    insan_onayina_giden_orani: float


def generate_daily_report(
    target_date: Optional[date] = None,
    *,
    tickets_db_path: Path | str = DEFAULT_TICKETS_DB_PATH,
) -> DailyReport:
    """Veritabanındaki, VERİLEN GÜNE ait ticket'ları okuyup kategori
    dağılımını, durum dağılımını ve toplam/ortalama önerilen tazminat
    tutarını özetler.

    "O güne ait" ölçütü olarak `created_at` (ticket'ın AÇILDIĞI an) kullanılır
    — yani rapor "bugün açılan şikâyetler"i özetler, "bugün kapatılanlar"ı
    değil; bu ikisi farklı olabilir (dün açılıp bugün insan onayıyla kapanan
    bir ticket, "dünün" raporuna girer). Farklı bir tanım isteniyorsa
    (ör. "bugün kapatılanlar") `resolved_at` sütunu üzerinden aynı mantıkla
    kolayca türetilebilir.

    Tutar hesaplarında SADECE compensation_amount_tl'si dolu olan ticket'lar
    sayılır (None olanlar, ör. "Diğer" kategorisi veya tutar önerilmeyen
    vakalar, paydaya dahil edilmez — aksi halde ortalama yanlış küçülürdü).
    """
    day = target_date or datetime.now(timezone.utc).date()
    day_str = day.isoformat()

    with _db_connection(Path(tickets_db_path)) as conn:
        rows = conn.execute(
            "SELECT * FROM support_tickets WHERE substr(created_at, 1, 10) = ? ORDER BY created_at",
            (day_str,),
        ).fetchall()

    tickets = [_row_to_ticket(r) for r in rows]
    kategori_dagilimi = Counter(t.category for t in tickets)
    durum_dagilimi = Counter(t.status for t in tickets)
    tutarlar = [t.compensation_amount_tl for t in tickets if t.compensation_amount_tl is not None]
    toplam_tutar = round(sum(tutarlar), 2) if tutarlar else 0.0
    ortalama_tutar = round(toplam_tutar / len(tutarlar), 2) if tutarlar else 0.0
    insana_giden = sum(
        1 for t in tickets
        if t.status == "Onay Bekliyor" or t.operator_decision is not None
    )

    return DailyReport(
        tarih=day_str,
        toplam_sikayet=len(tickets),
        kategori_dagilimi=dict(kategori_dagilimi),
        durum_dagilimi=dict(durum_dagilimi),
        toplam_onerilen_tazminat_tl=toplam_tutar,
        ortalama_onerilen_tazminat_tl=ortalama_tutar,
        insan_onayina_giden_sayisi=insana_giden,
        insan_onayina_giden_orani=round(insana_giden / len(tickets), 3) if tickets else 0.0,
    )


def format_daily_report_text(report: DailyReport) -> str:
    """generate_daily_report()'un çıktısını, bir terminale/log'a/e-postaya
    basılabilecek düz metin bir özet olarak biçimlendirir. Streamlit arayüzü
    kendi grafiklerini çizer; bu fonksiyon onun DIŞINDA (cron job, CLI,
    e-posta gönderimi gibi) kullanım senaryoları için eklenmiştir."""
    lines = [
        f"=== HızlıKargo Günlük Rapor — {report.tarih} ===",
        f"Toplam şikâyet (açılan): {report.toplam_sikayet}",
        f"İnsan onayına giden     : {report.insan_onayina_giden_sayisi} (%{report.insan_onayina_giden_orani * 100:.1f})",
        f"Toplam önerilen tazminat: {report.toplam_onerilen_tazminat_tl:.2f} TL",
        f"Ortalama önerilen tutar : {report.ortalama_onerilen_tazminat_tl:.2f} TL",
        "Kategori dağılımı:",
    ]
    for cat, n in sorted(report.kategori_dagilimi.items(), key=lambda kv: -kv[1]):
        lines.append(f"  - {cat}: {n}")
    lines.append("Durum dağılımı:")
    for status, n in sorted(report.durum_dagilimi.items(), key=lambda kv: -kv[1]):
        lines.append(f"  - {status}: {n}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 3) flag_for_human_review — kaydı "Onay Bekliyor" statüsüne alır
# --------------------------------------------------------------------------- #

def flag_for_human_review(
    ticket_id: str,
    reason: str,
    *,
    tickets_db_path: Path | str = DEFAULT_TICKETS_DB_PATH,
) -> SupportTicket:
    """Var olan bir ticket'ı insan onayı kuyruğuna alır: status = "Onay
    Bekliyor" olarak günceller ve nedeni (reason) kaydeder.

    Ne zaman çağrılır (Politika Dokümanı, Bölüm 7 ile birebir uyumlu):
      - Hesaplanan tazminat/iade tutarı HUMAN_REVIEW_COMPENSATION_THRESHOLD_TL
        (500 TL) üzerindeyse,
      - Sınıflandırma agent'ının güven skoru düşükse,
      - Her iade onayında ve her çift ödeme iddiasında (tutardan bağımsız),
      - Şikâyet çoklu niyet içeriyorsa.

    Bu fonksiyon EŞİK KONTROLÜNÜ KENDİSİ YAPMAZ: "500 TL'yi geçti mi" kararını
    agent/workflow katmanı verir (ör. should_route_to_human() yardımcı
    fonksiyonuyla, aşağıda), bu fonksiyon sadece kararı veri katmanına
    işler. Bunun nedeni: iş kuralı (neyin insana gideceği) ile veri erişimi
    (statüyü nasıl güncelleyeceği) birbirinden ayrı tutulmalı — yarın eşik
    500 TL'den 1000 TL'ye çıkarsa sadece iş kuralı tarafı değişir, bu
    fonksiyona dokunulmaz.

    Parametreler
    ------------
    ticket_id:
        create_support_ticket'ın döndürdüğü kimlik.
    reason:
        İnsan incelemecinin ilk bakışta neden burada olduğunu anlaması için
        kısa, somut bir gerekçe (ör. "Hesaplanan tazminat 2680 TL, 500 TL
        eşiğini aşıyor." veya "Sınıflandırma güven skoru 0.42, eşik 0.70
        altında.").

    Döner
    -----
    SupportTicket
        Güncellenmiş ticket'ın tam hali (status="Onay Bekliyor").

    Hatalar
    -------
    InvalidInputError
        ticket_id veya reason boşsa.
    TicketNotFoundError
        Böyle bir ticket_id kayıtlı değilse — agent'ın var olmayan bir
        ticket'ı "güncellediğini sanıp" sessizce devam etmesini önlemek için
        bilinçli olarak hata fırlatılır.
    """
    if not ticket_id or not str(ticket_id).strip():
        raise InvalidInputError("ticket_id boş olamaz.")
    if not reason or not str(reason).strip():
        raise InvalidInputError("reason boş olamaz (insan incelemecinin neden "
                                 "burada olduğunu bilmesi gerekir).")

    now = _now_iso()
    with _db_connection(Path(tickets_db_path)) as conn:
        cur = conn.execute(
            """
            UPDATE support_tickets
            SET status = 'Onay Bekliyor', review_reason = ?, updated_at = ?
            WHERE ticket_id = ?
            """,
            (str(reason).strip(), now, str(ticket_id).strip()),
        )
        if cur.rowcount == 0:
            raise TicketNotFoundError(f"'{ticket_id}' kimlikli ticket bulunamadı.")

        row = conn.execute(
            "SELECT * FROM support_tickets WHERE ticket_id = ?",
            (str(ticket_id).strip(),),
        ).fetchone()

    logger.info("Ticket insan onayına alındı: %s (neden: %s)", ticket_id, reason)
    return _row_to_ticket(row)


_VALID_RESOLUTION_STATUSES = {"Çözüldü", "Kapatıldı"}
_VALID_OPERATOR_DECISIONS = {"Onayla", "Düzenle", "Reddet"}


def close_ticket(
    ticket_id: str,
    *,
    final_response: Optional[str],
    resolved_by: Literal["Otomatik Sistem", "İnsan Operatör"],
    operator_decision: Optional[Literal["Onayla", "Düzenle", "Reddet"]] = None,
    status: Literal["Çözüldü", "Kapatıldı"] = "Kapatıldı",
    tickets_db_path: Path | str = DEFAULT_TICKETS_DB_PATH,
) -> SupportTicket:
    """Bir ticket'ı NİHAİ olarak sonuçlandırır: ya otomatik onaylanmış bir
    cevapla (karar kapısından geçmediği için) ya da bir insan operatörün
    [Onayla / Düzenle / Reddet] kararından sonra kapatır.

    Bu fonksiyon, create_support_ticket / flag_for_human_review'dan AYRI
    tutulmuştur çünkü "kaydı açma", "insana aktarma" ve "nihai sonuçlandırma"
    workflow'un üç farklı, birbirinden bağımsız denetlenebilir adımıdır; her
    biri kendi zaman damgası ve kendi log satırıyla iz bırakır.

    Parametreler
    ------------
    final_response:
        Müşteriye fiilen gönderilen/gönderilecek nihai metin. "Reddet"
        kararında None bırakılabilir (hiçbir otomatik cevap gönderilmez,
        vaka insan operatöre manuel devredilmiş sayılır).
    resolved_by:
        "Otomatik Sistem" (karar kapısından geçti, insan onayına hiç
        gitmedi) veya "İnsan Operatör" (insan onayına gittikten sonra
        kapatıldı).
    operator_decision:
        İnsan operatörün verdiği karar ("Onayla" | "Düzenle" | "Reddet");
        otomatik onaylanan vakalarda None kalır.
    status:
        "Kapatıldı" (varsayılan) veya "Çözüldü".
    """
    if operator_decision is not None and operator_decision not in _VALID_OPERATOR_DECISIONS:
        raise InvalidInputError(
            f"Geçersiz operator_decision: {operator_decision!r}. "
            f"Beklenen değerler: {sorted(_VALID_OPERATOR_DECISIONS)}"
        )
    if status not in _VALID_RESOLUTION_STATUSES:
        raise InvalidInputError(
            f"Geçersiz status: {status!r}. Beklenen değerler: {sorted(_VALID_RESOLUTION_STATUSES)}"
        )

    now = _now_iso()
    with _db_connection(Path(tickets_db_path)) as conn:
        cur = conn.execute(
            """
            UPDATE support_tickets
            SET status = ?, final_response = ?, operator_decision = ?,
                resolved_by = ?, resolved_at = ?, updated_at = ?
            WHERE ticket_id = ?
            """,
            (
                status,
                final_response.strip() if final_response else None,
                operator_decision,
                resolved_by,
                now,
                now,
                str(ticket_id).strip(),
            ),
        )
        if cur.rowcount == 0:
            raise TicketNotFoundError(f"'{ticket_id}' kimlikli ticket bulunamadı.")

        row = conn.execute(
            "SELECT * FROM support_tickets WHERE ticket_id = ?",
            (str(ticket_id).strip(),),
        ).fetchone()

    logger.info(
        "Ticket kapatıldı: %s | durum=%s | sonuçlandıran=%s | operatör_kararı=%s",
        ticket_id, status, resolved_by, operator_decision,
    )
    return _row_to_ticket(row)


# --------------------------------------------------------------------------- #
# İş kuralı yardımcıları (opsiyonel ama agent/workflow'un hayatını kolaylaştırır)
# --------------------------------------------------------------------------- #

def should_route_to_human(
    *,
    category: str,
    compensation_amount_tl: Optional[float] = None,
    classification_confidence: Optional[float] = None,
    confidence_threshold: float = 0.70,
) -> tuple[bool, Optional[str]]:
    """Politika Dokümanı Bölüm 7'deki kuralları tek bir yerde toplar ve
    (insana_git_mi, neden) ikilisi döndürür. Agent/workflow bu fonksiyonun
    sonucuna göre create_support_ticket + (gerekiyorsa) flag_for_human_review
    çağırır. Kuralların TEK bir yerde tanımlı olması, politika güncellendiğinde
    agent prompt'ları, workflow kodu ve bu fonksiyonun senkron kalmasını
    kolaylaştırır.
    """
    if category in {"İade", "Çift Ödeme", "Çoklu Niyet", "Kayıp", "Kayip"}:
        return True, f"Kategori '{category}' politika gereği her zaman insan onayı gerektirir."

    if (
        compensation_amount_tl is not None
        and compensation_amount_tl > HUMAN_REVIEW_COMPENSATION_THRESHOLD_TL
    ):
        return True, (
            f"Hesaplanan tutar {compensation_amount_tl:.2f} TL, "
            f"{HUMAN_REVIEW_COMPENSATION_THRESHOLD_TL:.0f} TL eşiğini aşıyor."
        )

    if (
        classification_confidence is not None
        and classification_confidence < confidence_threshold
    ):
        return True, (
            f"Sınıflandırma güven skoru {classification_confidence:.2f}, "
            f"eşik {confidence_threshold:.2f} altında."
        )

    return False, None


def export_tickets_to_json(
    output_path: Path | str,
    *,
    tickets_db_path: Path | str = DEFAULT_TICKETS_DB_PATH,
) -> Path:
    """SQLite'taki tüm ticket'ları insan tarafından okunabilir bir JSON
    dosyasına döker (rapor/debug amaçlı; sistemin kendisi bu dosyayı
    kullanmaz, tek kaynak-doğruluk -single source of truth- SQLite'tır)."""
    tickets = list_support_tickets(tickets_db_path=tickets_db_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump([asdict(t) for t in tickets], fh, ensure_ascii=False, indent=2)
    logger.info("Ticket dökümü yazıldı: %s (%d kayıt)", out, len(tickets))
    return out


# --------------------------------------------------------------------------- #
# Kendi kendini test (self-test) — `python tool_layer.py` ile çalıştırılır
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    import tempfile

    logger.info("Self-test başlıyor...")

    # Her çalıştırmada temiz bir ticket DB ile test etmek için geçici dosya
    # kullanıyoruz; gerçek kullanımda DEFAULT_TICKETS_DB_PATH kalıcıdır.
    with tempfile.TemporaryDirectory() as tmp:
        test_db = Path(tmp) / "test_tickets.db"

        # 1) get_order_details — var olan bir sipariş
        try:
            order = get_order_details("hk-100245")  # küçük harf + boşluk toleransı
            logger.info(
                "OK get_order_details: %s | gecikmeli mi=%s | hasarlı mı=%s",
                order.order_id, order.is_delayed(), order.is_damaged(),
            )
        except ToolLayerError as exc:
            logger.error("BEKLENMEYEN HATA (get_order_details): %s", exc)
            sys.exit(1)

        # 2) get_order_details — var olmayan sipariş -> OrderNotFoundError beklenir
        try:
            get_order_details("HK-999999")
            logger.error("HATA: olmayan sipariş için exception bekleniyordu.")
            sys.exit(1)
        except OrderNotFoundError:
            logger.info("OK: olmayan sipariş için OrderNotFoundError doğru fırlatıldı.")

        # 3) create_support_ticket
        ticket_id = create_support_ticket(
            customer_id="MUS-00582",
            category="Gecikme",
            priority="Yüksek",
            draft_response=(
                "Sayın müşterimiz, HK-100245 numaralı siparişinizde yaşanan "
                "7 günlük gecikme için özür dileriz; tazminat talebiniz "
                "incelemeye alınmıştır."
            ),
            status="Açık",
            complaint_text="HK-100245 numaralı siparişim 7 gündür gelmedi.",
            order_id="HK-100245",
            compensation_amount_tl=725.0,
            tickets_db_path=test_db,
        )
        logger.info("OK create_support_ticket: %s", ticket_id)
        created = get_support_ticket(ticket_id, tickets_db_path=test_db)
        assert created.complaint_text == "HK-100245 numaralı siparişim 7 gündür gelmedi."
        logger.info("OK: complaint_text ticket ile birlikte doğru saklandı.")

        # 4) should_route_to_human ile karar + flag_for_human_review
        route, reason = should_route_to_human(
            category="Gecikme", compensation_amount_tl=725.0
        )
        assert route is True
        reviewed = flag_for_human_review(ticket_id, reason, tickets_db_path=test_db)
        assert reviewed.status == "Onay Bekliyor"
        logger.info("OK flag_for_human_review: %s -> %s (%s)",
                    ticket_id, reviewed.status, reviewed.review_reason)

        # 5) flag_for_human_review — var olmayan ticket -> TicketNotFoundError
        try:
            flag_for_human_review("TCK-OLMAYAN", "test", tickets_db_path=test_db)
            logger.error("HATA: olmayan ticket için exception bekleniyordu.")
            sys.exit(1)
        except TicketNotFoundError:
            logger.info("OK: olmayan ticket için TicketNotFoundError doğru fırlatıldı.")

        # 6) list_support_tickets + export_tickets_to_json
        pending = list_support_tickets(status="Onay Bekliyor", tickets_db_path=test_db)
        assert len(pending) == 1 and pending[0].ticket_id == ticket_id
        dump_path = export_tickets_to_json(Path(tmp) / "dump.json", tickets_db_path=test_db)
        assert dump_path.exists()
        logger.info("OK list_support_tickets + export_tickets_to_json")

        # 7) generate_daily_report — bugün açılan tek ticket'ı özetlemeli
        report = generate_daily_report(tickets_db_path=test_db)
        assert report.toplam_sikayet == 1
        assert report.kategori_dagilimi.get("Gecikme") == 1
        assert report.toplam_onerilen_tazminat_tl == 725.0
        assert report.insan_onayina_giden_sayisi == 1  # flag_for_human_review ile "Onay Bekliyor"ya alınmıştı
        print("\n" + format_daily_report_text(report))
        logger.info("OK generate_daily_report + format_daily_report_text")

        # 8) close_ticket — nihai kapatma
        closed = close_ticket(
            ticket_id, final_response="Düzeltilmiş nihai cevap.",
            resolved_by="İnsan Operatör", operator_decision="Düzenle",
            tickets_db_path=test_db,
        )
        assert closed.status == "Kapatıldı" and closed.final_response == "Düzeltilmiş nihai cevap."
        logger.info("OK close_ticket")

    logger.info("Tüm self-test'ler BAŞARILI. ✅")
