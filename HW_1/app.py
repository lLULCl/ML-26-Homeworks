# Шаблон: github.com/Murcha1990/ML_AI26/blob/main/Week2_Regression/Streamlit/demo/app.py
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

folder = Path(__file__).parent
st.set_page_config(page_title="Цена автомобиля", page_icon="🚗")


@st.cache_resource
def load_model():
    with open(folder / "model.pickle", "rb") as file:
        return pickle.load(file)


artifacts = load_model()
model = artifacts["model"]
scaler = artifacts["scaler"]
features = artifacts["feature_names"]


def predict(data):
    X = data[features].copy()
    units = {"mileage": "kmpl|km/kg", "engine": "CC", "max_power": "bhp"}
    for col, unit in units.items():
        X[col] = X[col].astype("string").str.replace(
            rf"\s*({unit})\s*$", "", regex=True, case=False
        ).replace("", pd.NA)
    if X.empty or X.isna().all(axis=1).any():
        raise ValueError("В таблице есть пустые строки или нет данных.")
    if X.isna().any().any():
        for col in features:
            X[col] = X[col].astype(object).where(X[col].notna(), artifacts["medians"][col])
        st.info("Пропуски заполнены медианами обучающей выборки.")
    X = X.apply(pd.to_numeric, errors="coerce").astype(float)
    if not np.isfinite(X).all().all():
        raise ValueError("Проверьте числовые значения в CSV.")
    if (X[["seats", "year"]] % 1 != 0).any().any():
        raise ValueError("Год и число мест должны быть целыми.")
    limits = {"year": (1983, 2020), "km_driven": (0, 2360457), "seats": (2, 14),
              "engine": (624, 3604), "max_power": (0, 400), "mileage": (0, 42)}
    for col, (low, high) in limits.items():
        if not X[col].between(low, high).all():
            raise ValueError(f"Допустимые значения {col} от {low} до {high}.")
    return model.predict(scaler.transform(X)).round()


st.title("Цена подержанного автомобиля")
st.caption("Прогноз в Хайрульских рупиях (💎) для машин 1983–2020 годов выпуска.")
single, batch, eda, weights = st.tabs(["Одна машина", "Файл CSV", "Анализ данных", "Веса модели"])

with single:
    with st.form("car"):
        left, right = st.columns(2)
        year = left.slider("Год выпуска", 1983, 2020, 2016)
        km = left.number_input("Пробег, км", 0, 2360457, 65000, 1000)
        seats = left.number_input("Количество мест", 2, 14, 5)
        engine = right.number_input("Объём двигателя, см³", 624, 3604, 1498)
        power = right.number_input("Мощность, л. с.", 1.0, 400.0, 100.0)
        mileage = right.number_input("Пробег на 1 л или 1 кг топлива, км", 0.0, 42.0, 18.0)
        submitted = st.form_submit_button("Рассчитать цену", type="primary")

    if submitted:
        car = pd.DataFrame([dict(year=year, km_driven=km, seats=seats, engine=engine,
                                 max_power=power, mileage=mileage)])
        price = predict(car)[0]
        if price > 0:
            st.metric("Оценка стоимости", f"{price:,.0f} 💎".replace(",", " "))
        else:
            st.warning("Модель дала неположительную цену. Для этой машины оценка ненадёжна.")
    st.caption("На тестовой выборке 25,6% прогнозов отличались от цены продажи не более чем на 10%.")

with batch:
    st.write("Загрузите таблицу с разделителем-запятой. Обязательные столбцы")
    st.code(", ".join(features), language=None)
    st.download_button("Скачать пример CSV", (folder / "example.csv").read_bytes(), "example.csv")
    uploaded = st.file_uploader("Автомобили", type="csv")
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            missing = [col for col in features if col not in data]
            if missing:
                st.error("Отсутствуют столбцы " + ", ".join(missing))
            else:
                data["predicted_price"] = predict(data)
                if (data.predicted_price <= 0).any():
                    st.warning("Неположительные прогнозы ненадёжны и оставлены пустыми.")
                    data.loc[data.predicted_price <= 0, "predicted_price"] = np.nan
                st.dataframe(data, hide_index=True)
                st.download_button("Скачать прогнозы", data.to_csv(index=False).encode("utf-8-sig"),
                                   "predictions.csv", "text/csv")
        except (ValueError, UnicodeError) as error:
            st.error(f"Не удалось обработать файл. {error}")

with eda:
    df = pd.read_csv(folder / "eda.csv")
    st.subheader("Корреляции Пирсона")
    st.image(str(folder / "plots/correlation.png"), width="stretch")
    st.caption("Обучающая выборка. Среди числовых признаков сильнее всего с ценой связана мощность двигателя (r = 0,69).")

    st.subheader("Попарные распределения")
    st.caption("На диагонали показаны гистограммы. Чтобы рассмотреть отдельные пары, откройте график на весь экран.")
    for split, label in [("train", "Обучающая выборка · 5 840 машин"),
                         ("test", "Тестовая выборка · 1 000 машин")]:
        st.markdown(f"**{label}**")
        st.image(str(folder / f"plots/pairs_{split}.png"), width="stretch")

    st.subheader("Год выпуска и пробег")
    st.caption("Шкалы различаются. В обучающей выборке есть автомобиль с пробегом более 2 млн км, а в тестовой максимум составляет 375 тыс. км.")
    train_col, test_col = st.columns(2)
    train_col.image(str(folder / "plots/mileage_train.png"), caption="Обучающая выборка", width="stretch")
    test_col.image(str(folder / "plots/mileage_test.png"), caption="Тестовая выборка", width="stretch")

    
    st.subheader("Медианная цена по году выпуска")
    median = df.groupby("year").selling_price.median().reset_index()
    median.columns = ["Год выпуска", "Цена, 💎"]
    median["Год выпуска"] = median["Год выпуска"].astype(str)
    st.line_chart(median, x="Год выпуска", y="Цена, 💎")

with weights:
    st.subheader("Коэффициенты ElasticNet")
    st.write("На сколько рупий меняется прогноз при увеличении признака на одно стандартное отклонение, если остальные признаки не меняются.")
    names = ["Год выпуска", "Пробег", "Км/л или км/кг", "Объём двигателя", "Мощность", "Число мест"]
    coef = pd.DataFrame({"Признак": names, "Изменение цены, 💎": model.coef_.round()})
    st.bar_chart(coef, x="Признак", y="Изменение цены, 💎", horizontal=True)
    st.caption("Наибольший вес у мощности двигателя. Отрицательный вес пробега означает, что при большем пробеге прогноз ниже.")
