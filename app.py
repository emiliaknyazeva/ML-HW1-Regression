from pathlib import Path
import pickle
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).parent
st.set_page_config(page_title='Оценка автомобиля', layout='wide')
@st.cache_resource
def load_model():
    with open(ROOT / 'model.pickle', 'rb') as f:
        return pickle.load(f)

artifact = load_model()
model = artifact['pipeline']
data = pd.read_csv(ROOT / 'eda_data.csv')
st.title('Оценка стоимости автомобиля')
eda, prediction, weights = st.tabs(['Анализ данных', 'Прогноз', 'Коэффициенты'])
with eda:
    st.dataframe(pd.read_csv(ROOT / 'metrics.csv', index_col=0))
    feature = st.selectbox('Числовой признак', data.select_dtypes('number').columns)
    fig, ax = plt.subplots()
    ax.hist(data[feature], bins=40)
    ax.set_xlabel(feature)
    st.pyplot(fig)
    fig, ax = plt.subplots()
    sns.heatmap(data.corr(numeric_only=True), annot=True, fmt='.2f', ax=ax)
    st.pyplot(fig)
with prediction:
    mode = st.radio('Способ ввода', ['Один автомобиль', 'CSV'])
    if mode == 'Один автомобиль':
        row = {}
        for col in artifact['columns']:
            if col in ['fuel', 'seller_type', 'transmission', 'owner', 'seats']:
                row[col] = st.selectbox(col, sorted(data[col].unique()))
            else:
                row[col] = st.number_input(col, min_value=0.0, value=float(data[col].median()))
        if st.button('Предсказать стоимость'):
            value = model.predict(pd.DataFrame([row]))[0]
            st.metric('Прогноз цены (в единицах датасета)', f'{value:,.0f}')
            if value < 0: st.warning('Модель дала отрицательную цену; такой прогноз ненадёжен.')
    else:
        file = st.file_uploader('CSV с признаками автомобилей', type='csv')
        if file:
            try:
                frame = pd.read_csv(file)
                x = frame[artifact['columns']].copy()
                for col in artifact['medians']:
                    x[col] = pd.to_numeric(x[col].astype(str).str.split().str[0], errors='coerce').fillna(artifact['medians'][col])
                x[['engine', 'seats']] = x[['engine', 'seats']].astype(int)
                if x.isna().any().any(): raise ValueError('Есть пропуски в категориальных признаках')
                frame['predicted_price'] = model.predict(x)
                st.dataframe(frame)
                st.download_button('Скачать прогнозы', frame.to_csv(index=False).encode(), 'predictions.csv', 'text/csv')
            except Exception as e:
                st.error(f'Не удалось обработать файл: {e}')
with weights:
    names = model.named_steps['preprocess'].get_feature_names_out()
    coef = pd.Series(model.named_steps['model'].coef_, index=names).sort_values()
    fig, ax = plt.subplots(figsize=(9, 8))
    coef.plot.barh(ax=ax)
    st.pyplot(fig)
    st.caption('Числовые признаки стандартизированы, категории сравниваются с базовой категорией. Коэффициенты не доказывают причинность.')
