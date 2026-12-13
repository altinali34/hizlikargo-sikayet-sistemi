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