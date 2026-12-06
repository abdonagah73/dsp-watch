# شرح الكود والملفات بالبلدي — من التدريب لحد الويب سايت

المشروع مترتب في 4 مراحل واضحة جداً من الشمال لليمين:

```text
[المرحلة 1: التدريب] training/
   ├── 1_activity_recognition/ (داتا UCI HAR + train_activity.py/.ipynb + results/)
   └── 2_fall_detection/       (داتا SisFall + train_fall.py/.ipynb + results/)
            │
            ▼ تحفظ الموديل النهائي
[المرحلة 2: الموديلات] models/ (activity_model.pkl + fall_model.pkl + model_summary.json)
            │
            ▼ يقرأ من الهاردوير ويربط الموديلات
[المرحلة 3: الهاردوير والسيرفر] hardware/esp32_sensor.ino ──► backend/
   ├── sensor.py         (يستقبل قراءات ESP32 الحقيقية فقط عبر USB + يعد Samples Received)
   ├── preprocessing.py  (يحوّل 128 قراءة إلى 105 ميزة — نفس دالة التدريب 100%)
   ├── prediction.py     (يشغّل SVM + XGBoost ويمنع تكرار الإنذار)
   ├── database.py       (يحفظ السجل في guardian.db)
   └── main.py           (سيرفر FastAPI والربط بالموقع)
            │
            ▼
[المرحلة 4: الموقع] frontend/ (index.html + style.css + script.js)
   └── اسم المشروع في الوسط + عدادات رقمية حية لقراءات الـ ESP32 + سجل الحركات
```

---

## ملخص سريع لكل ملف لو المعيدة سألتك عنه

| الملف | وظيفته في جملة واحدة |
| :--- | :--- |
| [train_activity.py](file:///d:/dsp%20watch/training/1_activity_recognition/train_activity.py) & [train_activity.ipynb](file:///d:/dsp%20watch/training/1_activity_recognition/train_activity.ipynb) | قراءة UCI HAR، مقارنة 5 خوارزميات، وحفظ `activity_model.pkl` (`SVM RBF — 92.03%`). |
| [train_fall.py](file:///d:/dsp%20watch/training/2_fall_detection/train_fall.py) & [train_fall.ipynb](file:///d:/dsp%20watch/training/2_fall_detection/train_fall.ipynb) | قراءة SisFall، خفض التردد لـ 50 Hz، مقارنة 5 خوارزميات، وحفظ `fall_model.pkl` (`XGBoost — 99.70% Fall Recall`). |
| [model_summary.json](file:///d:/dsp%20watch/models/model_summary.json) | ملخص صيغة الموديلات النهائية ونتائجها اللي بيتعرض في الموقع. |
| [esp32_sensor.ino](file:///d:/dsp%20watch/hardware/esp32_sensor.ino) | قراءة الـ 6 محاور من MPU6050 بمعدل 50 Hz وإرسالهم عبر USB Serial. |
| [sensor.py](file:///d:/dsp%20watch/backend/sensor.py) | الاتصال الفعلي بمنفذ الـ ESP32 (`Connect` / `Disconnect`) وتحليل السطور وعدّ `samples_received`. |
| [preprocessing.py](file:///d:/dsp%20watch/backend/preprocessing.py) | استخراج الـ 105 ميزة من كل نافذة 128 عينة (المشتركة بين التدريب والسيرفر). |
| [prediction.py](file:///d:/dsp%20watch/backend/prediction.py) | تشغيل الموديلين المحفوظين + `Acknowledge` + Debouncing 10 ثواني. |
| [database.py](file:///d:/dsp%20watch/backend/database.py) | حفظ واسترجاع السجل في SQLite مع إغلاق الاتصال دائماً. |
| [main.py](file:///d:/dsp%20watch/backend/main.py) | نقاط الـ API (`/api/connect`, `/api/disconnect`, `/api/models`, `/api/history`, `WS /ws`). |
| [index.html](file:///d:/dsp%20watch/frontend/index.html) + [script.js](file:///d:/dsp%20watch/frontend/script.js) | عنوان **Guardian** في المنتصف، عدادات رقمية حية للـ 6 محاور والمحصلة وعدد القراءات، وأزرار توصيل ESP32. |
