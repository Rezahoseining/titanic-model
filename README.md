# 🌳 مدل پیش‌بینی بقای تایتانیک با درخت تصمیم

این پروژه یک **مدل یادگیری ماشین ساده ولی قوی** برای پیش‌بینی بقای مسافران کشتی تایتانیک می‌سازد.  
با استفاده از الگوریتم **درخت تصمیم (Decision Tree)**، دقتی بیش از **80%** حاصل می‌شود.

---

## 📊 مراحل پروژه

1. **بارگذاری داده** از منبع عمومی (DatascienceDojo)
2. **پاک‌سازی داده**:
   - جایگزینی مقادیر گمشده در `Age` و `Embarked`
   - تبدیل `Sex` به عدد
   - حذف ستون‌های غیرضروری (`Name`, `Ticket`, ...)
   - کدگذاری `Embarked` با One-Hot
3. **آموزش مدل** با `DecisionTreeClassifier`
4. **ارزیابی** با دقت و گزارش طبقه‌بندی
5. **ذخیره مدل** برای استفادهٔ بعدی
6. **رسم درخت تصمیم** برای تفسیرپذیری

---

## 📁 ساختار پروژه
titanic-model/
├── titanic_model.py
├── README.md
├── requirements.txt
├── classification_report.txt
├── feature_importances.csv
├── models/
│ └── titanic_decision_tree.pkl
└── plots/
└── decision_tree.png


---

## ▶️ نحوه اجرا

```bash
pip install -r requirements.txt
python titanic_model.py