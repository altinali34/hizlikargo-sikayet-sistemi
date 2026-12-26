# HızlıKargo Müşteri Şikâyet Analiz ve Yönlendirme Sistemi

Müşteri şikâyetlerini sınıflandıran, sipariş veritabanından kayıt sorgulayan, politika dokümanından (RAG) uygun kuralı getirip cevap taslağı üreten, karar kapısı (guardrail) üzerinden riskli vakaları insan onayına yönlendiren ve günlük rapor üreten uçtan uca karar destek uygulaması.

## Kurulum

```bash
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Mac / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Ortam Değişkenleri
$env:TELEGRAM_BOT_TOKEN="BOT_TOKENIN"
- `TELEGRAM_BOT_TOKEN`: Telegram botu için zorunlu
- `ANTHROPIC_API_KEY`: İsteğe bağlı (yoksa offline/demo akışı çalışır)

## Çalıştırma
- Telegram botu: `python telegram_bot.py`
- Arayüz: `streamlit run streamlit_app.py`

