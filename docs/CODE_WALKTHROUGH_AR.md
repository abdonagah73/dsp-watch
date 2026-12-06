# شرح الكود بالبلدي — ملف بملف (خريطة سهلة لفهم كل المشروع)

المشروع بعد التبسيط (V3) بقى متقسّم لـ **9 ملفات أساسية بس** عشان أي حد يقدر يفتحه ويفهمه بسهولة:

```text
[1] hardware/esp32_sensor.ino  ──► يقرأ 6 أرقام من MPU6050 ويبعتهم بالـ USB
           │
           ▼
[2] backend/sensor.py          ──► يستلم الأرقام من الـ USB (أو يولّد DEMO لو مفيش سلك)
           │
           ▼
[3] backend/preprocessing.py   ──► يحوّل 128 قراءة إلى 105 ميزة رقمية
           │
           ▼
[4] backend/prediction.py      ──► يدي الـ 105 ميزة لـ SVM و XGBoost ويطلع النتيجة
           │
           ▼
[5] backend/database.py        ──► يحفظ السجل في SQLite (guardian.db)
           │
           ▼
[6] backend/main.py            ──► سيرفر FastAPI يربط كل اللي فات بالموقع
           │
           ▼
[7-9] frontend/{index.html, style.css, script.js}  ──► شاشة العرض في المتصفح
```

---

## 1. كود الهاردوير: [esp32_sensor.ino](file:///d:/dsp%20watch/hardware/esp32_sensor.ino)
ده الكود اللي بيتحرق على الـ ESP32 من Arduino IDE:
- **`initMPU6050()`**: بيتأكد إن الحساس متوصل (على عنوان `0x68` أو `0x69`)، ويصحّيه من وضع النوم، ويضبطه على `±8g` و`±1000°/s` وفلتر `21 Hz`.
- **`readMPU6050()`**: يقرأ الـ 14 بايت من الحساس ويحوّلهم لـ 6 أرقام مفهومة (`ax, ay, az` بالـ `g` و`gx, gy, gz` بالـ `rad/s`).
- **`loop()`**: يستنى بالظبط `20,000` ميكروثانية (= `50` مرة في الثانية) ويبعت سطر CSV زي:
  `0.0500,-0.1200,0.9800,0.0100,-0.0200,0.0050`
- لو السلك اتهز والحساس فصل، يبعت `ERR,MPU6050_DISCONNECTED` ويحاول يشغّله تاني لوحده.

---

## 2. استقبال الحساس والمحاكاة: [sensor.py](file:///d:/dsp%20watch/backend/sensor.py)
ملف واحد فيه كلاس `SensorManager`:
- **`parse_serial_line()`**: دالة صغيرة بتاخد السطر اللي جاي من الـ ESP32 وتفصل الـ 6 أرقام، ولو السطر فاضي أو `INFO` بتتجاهله، ولو `ERR` بتسجل الخطأ.
- **`_generate_demo_sample()`**: لو إحنا في `DEMO MODE` (مفيش هاردوير متوصل)، بتحسب موجات حركة طبيعية للمشي أو الوقوف أو الجلوس أو السقوط الحر + الصدمة.
- **`set_mode()`**: بيحوّل بين `DEMO` و`LIVE` (فتح/قفل منفذ COM).

---

## 3. الميزات الموحّدة: [preprocessing.py](file:///d:/dsp%20watch/backend/preprocessing.py)
ده **"أهم ملف علمي في المشروع"** لأن ملفات التدريب والسيرفر الاتنين بيستوردوا منه نفس الدالة بالحرف:
- **`extract_features(window)`**: بياخد جدول مقاسه `128 × 6` (ثانيتين ونصف) ويرجّع `105` رقم يلخصوا الحركة (متوسطات، تشتت، محصلة تسارع، FFT ترددات، وتغير ميل الجسم).
- **`compute_biomechanical_fall_score(window)`**: حسابات فيزيائية مساعدة (أعلى صدمة `peak_g` وتغيّر الزاوية `tilt_change_deg`) بتفيد في التشخيص وكبديل احتياطي.

---

## 4. محرك التنبؤ: [prediction.py](file:///d:/dsp%20watch/backend/prediction.py)
كلاس `PredictionEngine`:
- **`load_models()`**: بيحمّل الموديلين الجاهزين من فولدر `models/` (`activity_model.pkl` و`fall_model.pkl` والـ `scalers`).
- **`add_sample()`**: عنده طابور (`deque`) يشيل أحدث `128` قراءة؛ كل ما يتجمع `25` قراءة جديدة (`0.5` ثانية)، يشغّل **`predict_window()`**.
- **`predict_window()`**:
  1. يسأل `SVM` عن نوع النشاط.
  2. يسأل `XGBoost` هل ده سقوط ولا لأ.
  3. يعمل **Debouncing (10 ثواني)**: أول ما يلقط سقوط يخلي `is_new_alert = True` مرة واحدة بس، والباقي `False` عشان ميعملش إزعاج متكرر.
- **`acknowledge_fall()`**: يمسح الشريط الأحمر من الشاشة لما المستخدم يضغط تأكيد.

---

## 5. قاعدة البيانات: [database.py](file:///d:/dsp%20watch/backend/database.py)
أربع دوال صغيرة بس على ملف `backend/guardian.db`:
- **`init_db()`**: يعمل جدول `prediction_history` لو مش موجود ويفعّل وضع `WAL` عشان السرعة وعدم التجميد.
- **`log_prediction()`**: يحفظ صف جديد (الوقت، النشاط، الثقة، هل سقوط؟، والوضع `DEMO`/`LIVE`).
- **`get_recent_history()`**: يجيب آخر 25 أو 50 حركة من الأحدث للأقدم.
- **`_connect()`**: بيضمن قفل الاتصال دايماً في `finally` بعد كل عملية.

---

## 6. السيرفر والربط: [main.py](file:///d:/dsp%20watch/backend/main.py)
ده "المايسترو" اللي بيشغّل كل حاجة مع بعض:
- **`lifespan`**: أول ما السيرفر يقوم يفتح قاعدة البيانات ويحمّل الموديلين ويشغّل حلقة الخلفية `_telemetry_loop`.
- **`_telemetry_loop()`**: 50 مرة في الثانية تجيب قراءة من `sensor` ← تديها لـ `engine` ← لو طلع تنبؤ تحفظه في SQLite ← وتبعت التحديث لحظياً للمتصفح عبر `WebSocket /ws`. *(كل العمليات التقيلة بتشتغل في `asyncio.to_thread` عشان الموقع يفضل سريع).*
- **روابط الـ API:** `/api/status`, `/api/current-reading`, `/api/prediction`, `/api/history`, `/api/ports`, `/api/mode`, `/api/demo/scenario`, `/api/fall/acknowledge`.

---

## 7. واجهة الموقع: `frontend/`
- **[index.html](file:///d:/dsp%20watch/frontend/index.html)**: الهيكل والـ 6 أقسام (الهيدر، النشاط الحالي، حالة السقوط، 6 بطاقات للحساس + مكان الرسم البياني، سجل الحركات، معلومات النظام وأزرار التحكم).
- **[style.css](file:///d:/dsp%20watch/frontend/style.css)**: الألوان الهادئة (`#F7F8FA`, `#527A78`, `#5A9B78`, `#D96B6B`) وتجاوب الموبايل والكمبيوتر.
- **[script.js](file:///d:/dsp%20watch/frontend/script.js)**: ملف واحد متقسم لـ 5 أجزاء واضحة: يرسم الشارت بـ Chart.js، يستقبل بيانات `WebSocket /ws` ويحدّث الشاشة، ويبعت أوامر تغيير الوضع (`DEMO`/`LIVE`) أو تجربة السقوط.

---

## 8. ملفات التدريب (تُستخدم عند إعادة التدريب فقط — غير مطلوبة وقت التشغيل)
- **[train_activity_model.py](file:///d:/dsp%20watch/ml/train_activity_model.py)**: قارن 5 موديلات على UCI HAR واختار `SVM (RBF)` وحفظه في `models/activity_model.pkl`.
- **[train_fall_model.py](file:///d:/dsp%20watch/ml/train_fall_model.py)**: قارن 5 موديلات على SisFall واختار `XGBoost` وحفظه في `models/fall_model.pkl`.

---

## مرجع سريع: "لو الدكتور سألك وريني الكود اللي بيعمل كذا..."

| سؤال الدكتور | تفتح له الملف ده |
| :--- | :--- |
| "فين كود الـ ESP32؟" | [hardware/esp32_sensor.ino](file:///d:/dsp%20watch/hardware/esp32_sensor.ino) |
| "فين الـ 105 ميزة؟" | دالة `extract_features` في [backend/preprocessing.py](file:///d:/dsp%20watch/backend/preprocessing.py) |
| "فين كود الموديل ومنع تكرار الإنذار؟" | `predict_window` في [backend/prediction.py](file:///d:/dsp%20watch/backend/prediction.py) |
| "فين كود الـ FastAPI والـ WebSocket؟" | [backend/main.py](file:///d:/dsp%20watch/backend/main.py) |
| "فين كود قراءة الـ USB Serial؟" | `parse_serial_line` و`_read_live_sample` في [backend/sensor.py](file:///d:/dsp%20watch/backend/sensor.py) |
| "فين كود الموقع؟" | [frontend/index.html](file:///d:/dsp%20watch/frontend/index.html) و[frontend/script.js](file:///d:/dsp%20watch/frontend/script.js) |
