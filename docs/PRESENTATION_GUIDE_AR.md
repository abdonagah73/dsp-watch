# دليل المناقشة والعرض — نظام Guardian (نسخة ESP32 الحقيقية)

الدليل ده مكتوب بالبلدي عشان تشرحوا المشروع للمعيدة أو الدكتور **من الصفر لحد الموقع** خطوة بخطوة بثقة كاملة.

---

## 1. ترتيب الشرح قدام المعيدة (4 خطوات من الصفر)

### 🔹 الخطوة 1: الداتا سيت والتدريب (`training/`)
1. افتحي فولدر [training/1_activity_recognition/](file:///d:/dsp%20watch/training/1_activity_recognition/train_activity.ipynb):
   - الداتا سيت كاملة جوا `dataset/UCI HAR Dataset/`.
   - افتحي النوتبوك [train_activity.ipynb](file:///d:/dsp%20watch/training/1_activity_recognition/train_activity.ipynb) أو الكود [train_activity.py](file:///d:/dsp%20watch/training/1_activity_recognition/train_activity.py) وورّيها مقارنة الـ 5 موديلات ونتايجها جوا `results/` (أفضل موديل `SVM RBF` بدقة **92.03%**).
2. افتحي فولدر [training/2_fall_detection/](file:///d:/dsp%20watch/training/2_fall_detection/train_fall.ipynb):
   - الداتا سيت كاملة جوا `dataset/SisFall_dataset/` (4,505 ملف).
   - افتحي [train_fall.ipynb](file:///d:/dsp%20watch/training/2_fall_detection/train_fall.ipynb) وورّيها تحويل الوحدات وخفض التردد من `200 Hz` إلى `50 Hz` وتقسيم الأشخاص، وأفضل موديل `XGBoost` بنسبة **Fall Recall = 99.70%** (`FN=4` فقط من 1,350).

### 🔹 الخطوة 2: صيغة حفظ الموديل النهائي (`models/`)
- بعد انتهاء التدريب، النظام حفظ الموديلات النهائية بصيغة `.pkl` (Joblib) في فولدر `models/` مع ملف ملخص نهائي [model_summary.json](file:///d:/dsp%20watch/models/model_summary.json):
  - `activity_model.pkl` + `scaler.pkl` + `preprocessing.pkl`
  - `fall_model.pkl` + `fall_scaler.pkl`

### 🔹 الخطوة 3: ربط الهاردوير ([esp32_sensor.ino](file:///d:/dsp%20watch/hardware/esp32_sensor.ino))
- الـ ESP32 بيقرأ الـ 6 محاور من MPU6050 بمعدل `50 Hz` ويبعتهم عبر USB Serial.

### 🔹 الخطوة 4: السيرفر والموقع الحقيقي (`backend/` + `frontend/`)
1. شغّلي السيرفر:
   ```bash
   python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
2. افتحي **http://127.0.0.1:8000**:
   - الواجهة بسيطة جداً: اسم المشروع **Guardian** في الوسط، عدادات رقمية حية للقراءات الحقيقية من الـ ESP32 (بدون أي محاكاة أو رسم موجات `sin`).
   - اختاري منفذ الـ COM واضغطي **Connect ESP32** فتبدأ العدادات تعد القراءات الحقيقية (`Samples Received`, `Accel X/Y/Z`, `Gyro X/Y/Z`, `Total Accel`) ويبدأ التصنيف الفوري.
   - **اختبار سقوط آمن:** أسقطي الحساس المثبت برفق على **مخدة ناعمة** من ارتفاع ~50 سم (لا تطلبي من أي شخص السقوط).

---

## 2. أهم الأسئلة المتوقعة وإجاباتها السهلة

- **س: ليه نافذة 128 عينة (2.56 ثانية) عند 50 Hz؟**  
  لأن الحركة والسقوط أحداث زمنية مش قراءة لحظية؛ والـ `50 Hz` بتطابق UCI HAR ومعدل الـ MPU6050 بدون ضغط على الـ USB.
- **س: إزاي ربطتوا نتايج التدريب بالموقع؟**  
  ملفات التدريب في `training/` استعملت نفس دالة الـ 105 ميزة الموجودة في `backend/preprocessing.py` وحفظت الموديلات النهائية في `models/`، والسيرفر (`backend/prediction.py`) بيحمّل نفس الموديلات ويحسب نفس الـ 105 ميزة من قراءات الـ ESP32 الحقيقية.
- **س: ليه ركزتوا على Fall Recall؟**  
  عشان تفويت سقوط حقيقي (False Negative) أخطر بكتير من الإنذار الكاذب؛ وموديل XGBoost حقق **99.70% Fall Recall** على 10 أشخاص اختبار جداد تماماً.
- **س: إيه فايدة الـ Debouncing (10 ثواني)؟**  
  عشان السقوط الواحد ما يكررش 10 إنذارات في سجل الـ SQLite، وزرار `Acknowledge Alert` بيقفل التنبيه بعد الاطلاع عليه.
