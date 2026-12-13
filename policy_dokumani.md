# HızlıKargo Müşteri Hizmetleri ve Tazminat Politikası

*Sürüm 1.0 — Bu doküman, LLM/RAG/Agentic AI tabanlı Müşteri Şikâyet Analiz ve Yönlendirme Sistemi projesi kapsamında, hayali "HızlıKargo" senaryosu için hazırlanmış kurgusal bir politika metnidir ve gerçek bir şirketin politikasını yansıtmaz.*

## Amaç ve Kapsam

Bu politika, HızlıKargo müşterilerinin siparişleriyle ilgili yaşadığı gecikme, hasar, iade ve çift ödeme gibi durumlarda uygulanacak kuralları, tazminat tutarlarını ve onay süreçlerini tanımlar. Politika; müşteri hizmetleri temsilcileri, otomatik şikâyet yönetim sistemi (agentic AI) ve denetim/insan onayı süreçleri için tek referans kaynağıdır. Sistemin otomatik ürettiği her cevap taslağı bu dokümana dayanmalı, dokümanda yer almayan durumlar insan onayına yönlendirilmelidir.

## Tanımlar

- **Söz Verilen Teslim Tarihi:** Sipariş onayında müşteriye bildirilen tahmini teslim tarihi.
- **Gecikme:** Ürünün, söz verilen teslim tarihinden sonra teslim edilmesi veya henüz teslim edilmemiş olması.
- **Hasar:** Ürünün kargo sürecinde kırılması, çizilmesi, eksik/bozuk parça ile teslim edilmesi.
- **İade:** Müşterinin, üründe herhangi bir kusur olmaksızın cayma hakkını kullanarak ürünü geri göndermesi.
- **Çift Ödeme (Mükerrer Tahsilat):** Aynı sipariş için müşteriden birden fazla kez ödeme tahsil edilmesi.
- **Risk Eşiği:** Tazminat veya iade tutarının 500 TL olduğu, bu tutarın üzerindeki kararların zorunlu olarak insan onayından geçtiği sınır değer.

## Teslimat Gecikmesi ve Tazminat Kuralları

HızlıKargo, söz verilen teslim tarihinden sonra ulaşan her sipariş için gecikme süresine göre kademeli bir tazminat uygular. Müşteri "siparişim gelmedi", "kargom gecikti", "ne zaman teslim edilecek" gibi bir şikâyet ilettiğinde, önce söz verilen teslim tarihiyle fiili durum karşılaştırılır ve aşağıdaki tabloya göre aksiyon alınır:

| Gecikme Süresi | Uygulanacak Aksiyon |
| --- | --- |
| 1 iş günü | Özür mesajı, ek aksiyon yok. |
| 2–3 iş günü | Sipariş tutarının %5'i karşılığında alışveriş kuponu (otomatik). |
| 4–6 iş günü | Sipariş tutarının %10'u karşılığında kupon **veya** kargo ücreti iadesi (otomatik, tutar 500 TL'yi aşmıyorsa). |
| 7 iş günü ve üzeri | Sipariş tutarının %15–%20'si aralığında tazminat; **tutar veya süre fazla olduğundan karar insan onayına sunulur.** |

Genel kural: Hesaplanan tazminat tutarı 500 TL'yi aşıyorsa veya gecikme 7 iş gününü geçiyorsa, dosya otomatik olarak insan onayına yönlendirilir; sistem müşteriye sadece "talebiniz incelemeye alındı" bilgisi verir, kesin tutarı taahhüt etmez. Kargo takip numarası güncellenmiyorsa veya gecikme bir hafta aşıldıysa, sipariş "kayıp" olarak değerlendirilip aynı şekilde insan onayına alınır.

## Hasarlı Ürün Politikası

1. Müşteri, hasarı fark ettiği andan itibaren **48 saat içinde** fotoğraf/video ile bildirmelidir.
2. Hasar bedeli ürün tutarının **500 TL'yi aşmadığı** durumlarda: sistem otomatik olarak değişim veya tam iade başlatabilir.
3. Hasar bedeli **500 TL'yi aştığında**: dosya zorunlu olarak insan onayına gider; kargo firmasıyla sorumluluk paylaşımı ve ekspertiz süreci devreye girebilir.
4. Elektronik, mobilya ve beyaz eşya gibi yüksek değerli ürünlerde, tutardan bağımsız olarak ek fotoğraf kanıtı istenir.
5. Kullanım kaynaklı (müşteri hatası) hasarlar bu politika kapsamında değerlendirilmez.

## İade Politikası

- Müşteriler, ürünü teslim aldıktan itibaren **14 gün içinde**, kullanılmamış ve orijinal ambalajında olmak kaydıyla iade edebilir.
- İade talepleri, **tutardan bağımsız olarak her zaman insan onayına tabidir**; sistem yalnızca talebi kaydeder, ön inceleme yapar ve ilgili birime yönlendirir, nihai onayı vermez.
- Kozmetik, iç giyim ve kişiye özel üretilmiş ürünlerde iade kabul edilmez; bu istisna otomatik olarak müşteriye bildirilir, ancak itiraz durumunda yine insana aktarılır.
- Onaylanan iadelerde bedel, ödeme yönteminin izin verdiği en kısa sürede (kredi kartı: 3–7 iş günü, havale: 1–3 iş günü) iade edilir.

## Çift Ödeme / Yanlış Ücretlendirme

- Müşterinin mükerrer tahsilat bildirdiği her durum, tutardan bağımsız olarak **zorunlu insan/muhasebe onayına** yönlendirilir; sistem otomatik para iadesi gerçekleştiremez.
- Destek ekibi, banka/ödeme sağlayıcısı kayıtlarıyla doğrulama yapmadan geri ödeme işlemi başlatamaz.
- Doğrulanan mükerrer tahsilatlarda fazladan alınan tutar, orijinal ödeme yöntemine iade edilir; doğrulama süreci en geç **5 iş günü** içinde sonuçlandırılır.

## Onay Eşikleri ve İnsan Onayı Gerektiren Durumlar

Aşağıdaki durumların tamamında, sistem bir cevap taslağı hazırlayabilir ancak nihai onay ve gönderim insana bırakılır:

- Hesaplanan tazminat veya iade tutarı **500 TL'yi aşan** her durum.
- Her türlü **iade onayı** (tutardan bağımsız).
- Her türlü **çift ödeme / mükerrer tahsilat** iddiası.
- Bir şikâyette **birden fazla niyetin** bir arada bulunduğu durumlar (örn. hem gecikme hem hasar).
- Sınıflandırma agent'ının **güven skorunun düşük** olduğu, kategorisi net ayırt edilemeyen belirsiz şikâyetler.
- Resmî/yasal dille yazılmış, hukuki başvuru veya basın/sosyal medya tehdidi içeren şikâyetler.

## Şikâyet Sınıflandırma Kategorileri

Sistem, gelen şikâyetleri şu ana kategorilerden birine (veya birkaçına) atar: **Gecikme, Hasar, İade, Çift Ödeme, Çoklu Niyet, Belirsiz.** Her kategori için beklenen aksiyon bu politikanın ilgili maddesinde tanımlanmıştır; RAG bileşeni, cevap taslağını üretirken ilgili maddeyi bu dokümandan getirir.

## Hizmet Seviyesi Taahhütleri (SLA)

| Şikâyet Türü | İlk Yanıt Süresi | Çözüm Hedefi |
| --- | --- | --- |
| Gecikme | 2 saat | 24 saat |
| Hasar | 4 saat | 48 saat |
| İade | 4 saat | 3 iş günü |
| Çift Ödeme | 2 saat | 5 iş günü |
| Çoklu Niyet / Belirsiz | 2 saat | İnceleme süresine göre değişir |

## Yürürlük ve Güncelleme

Bu politika, proje kapsamında kurgulanan test senaryoları için referans alınmak üzere hazırlanmıştır; gerçek işletme kararlarında kullanılmaz. Politika, proje ekibi tarafından gerekli görüldükçe güncellenebilir; her güncellemede sürüm numarası artırılır.
