import streamlit as st
import pandas as pd
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# Налаштування сторінки
st.set_page_config(page_title="СППР: Лісовий масив", layout="wide")

st.title("🌲 СППР: Таксація лісового масиву")
st.markdown("Модель побудована на основі трикутних функцій належності.")

# --- 1. ОПИС ПАРАМЕТРІВ ---
with st.expander("ℹ️ ДОВІДНИК ПАРАМЕТРІВ", expanded=False):
    col_h1, col_h2, col_h3, col_h4 = st.columns(4)
    with col_h1:
        st.info("🌳 **Життєздатність**")
        st.write("**0-4**: Низька\n\n**2-8**: Середня\n\n**6-10**: Висока")
    with col_h2:
        st.warning("☀️ **Конкуренція**")
        st.write("**0-4**: Низька\n\n**2-8**: Середня\n\n**6-10**: Висока")
    with col_h3:
        st.success("🍂 **Порода**")
        st.write("**Дуб**: Головна (10)\n\n**Черешня**: Біорізноманіття (6)\n\n**Граб**: Допоміжна (2.5)")
    with col_h4:
        st.error("📊 **Пріоритет**")
        st.write("**0.0-0.4**: Оберігати\n\n**0.2-0.8**: Залишити\n\n**0.6-1.0**: Зрізати")

# --- 2. ВІЗУАЛІЗАЦІЯ ФУНКЦІЙ (ЯК У СТАТТІ) ---
st.subheader("📈 Математична модель (Функції належності)")

def plot_sabov_style_mfs():
    # Шкали
    x_v = np.arange(0, 11, 0.1) # 0-10
    x_p = np.arange(0, 1.01, 0.01) # 0.0-1.0
    
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
    
    # 1. ЖИТТЄЗДАТНІСТЬ (Vitality) - Точно як у статті (Low, Medium, High)
    # Low: [0, 0, 4]
    v_low = fuzz.trimf(x_v, [0, 0, 4])
    # Medium: [2, 5, 8] - Симетричний трикутник
    v_med = fuzz.trimf(x_v, [2, 5, 8])
    # High: [6, 10, 10]
    v_high = fuzz.trimf(x_v, [6, 10, 10])
    
    ax1.plot(x_v, v_low, 'r', linewidth=2, label='Низька [0, 0, 4]')
    ax1.plot(x_v, v_med, 'orange', linewidth=2, label='Середня [2, 5, 8]')
    ax1.plot(x_v, v_high, 'g', linewidth=2, label='Висока [6, 10, 10]')
    ax1.set_title("Життєздатність")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # 2. КОНКУРЕНЦІЯ (Competition) - Ті самі трикутники
    c_low = fuzz.trimf(x_v, [0, 0, 4])
    c_med = fuzz.trimf(x_v, [2, 5, 8])
    c_high = fuzz.trimf(x_v, [6, 10, 10])
    
    ax2.plot(x_v, c_low, 'g', linewidth=2, label='Низька')
    ax2.plot(x_v, c_med, 'orange', linewidth=2, label='Середня')
    ax2.plot(x_v, c_high, 'r', linewidth=2, label='Висока')
    ax2.set_title("Конкуренція")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # 3. ПРІОРИТЕТ (Priority) - Масштабуємо на 0.0 - 1.0
    # Low (Оберігати): [0, 0, 0.4]
    p_prot = fuzz.trimf(x_p, [0, 0, 0.4])
    # Medium (Залишити): [0.2, 0.5, 0.8]
    p_keep = fuzz.trimf(x_p, [0.2, 0.5, 0.8])
    # High (Зрізати): [0.6, 1.0, 1.0]
    p_cut = fuzz.trimf(x_p, [0.6, 1.0, 1.0])

    ax3.plot(x_p, p_prot, 'darkgreen', linewidth=2, label='Оберігати')
    ax3.plot(x_p, p_keep, 'blue', linewidth=2, label='Залишити')
    ax3.plot(x_p, p_cut, 'red', linewidth=2, label='Зрізати')
    ax3.set_title("Індекс пріоритету")
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    plt.tight_layout()
    return fig

st.pyplot(plot_sabov_style_mfs())
st.divider()

# --- 3. ДАНІ ТА ТАБЛИЦЯ ---
species_map = {
    "Дуб скельний (Головна)": 9.5,
    "Черешня (Біо-різноманіття)": 6.0,
    "Граб (Допоміжна)": 2.5
}

if 'forest_data' not in st.session_state:
    st.session_state.forest_data = pd.DataFrame({
        'ID': range(1, 11),
        'Порода': ["Дуб скельний (Головна)"]*4 + ["Граб (Допоміжна)"]*4 + ["Черешня (Біо-різноманіття)"]*2,
        'Vitality (0-10)': [10, 8, 9, 4, 7, 3, 9, 2, 8, 5],
        'Competition (0-10)': [1, 3, 2, 8, 2, 9, 1, 9, 4, 6]
    })

col_in, col_res = st.columns([1, 1])

with col_in:
    st.subheader("📝 Журнал таксації")
    edited_df = st.data_editor(st.session_state.forest_data, num_rows="dynamic", use_container_width=True,
                               column_config={"Порода": st.column_config.SelectboxColumn("Порода", options=list(species_map.keys()))})
    analyze_btn = st.button("🚀 Розрахувати", type="primary", use_container_width=True)

# --- 4. ENGINE (ТІЛЬКИ ТРИКУТНИКИ) ---
def run_scientific_fuzzy(v, c, s):
    # Antecedents
    vitality = ctrl.Antecedent(np.arange(0, 11, 1), 'vitality')
    competition = ctrl.Antecedent(np.arange(0, 11, 1), 'competition')
    value = ctrl.Antecedent(np.arange(0, 11, 1), 'value')
    # Consequent
    priority = ctrl.Consequent(np.arange(0, 1.01, 0.01), 'priority')

    # Функції належності (Сабов-style: trimf)
    # [0, 0, 4], [2, 5, 8], [6, 10, 10]
    vitality['low'] = fuzz.trimf(vitality.universe, [0, 0, 4])
    vitality['med'] = fuzz.trimf(vitality.universe, [2, 5, 8])
    vitality['high'] = fuzz.trimf(vitality.universe, [6, 10, 10])

    competition['low'] = fuzz.trimf(competition.universe, [0, 0, 4])
    competition['med'] = fuzz.trimf(competition.universe, [2, 5, 8])
    competition['high'] = fuzz.trimf(competition.universe, [6, 10, 10])

    value['low'] = fuzz.trimf(value.universe, [0, 0, 5])
    value['med'] = fuzz.trimf(value.universe, [2, 5, 8])
    value['high'] = fuzz.trimf(value.universe, [6, 10, 10])

    # Вихід (3 зони)
    priority['protect'] = fuzz.trimf(priority.universe, [0, 0, 0.4])
    priority['keep'] = fuzz.trimf(priority.universe, [0.2, 0.5, 0.8])
    priority['cut'] = fuzz.trimf(priority.universe, [0.6, 1.0, 1.0])

    # Правила
    rules = [
        # Хворі - рубаємо
        ctrl.Rule(vitality['low'], priority['cut']),
        
        # Еліта - бережемо
        ctrl.Rule(vitality['high'] & value['high'], priority['protect']),
        
        # Конкуренція
        ctrl.Rule(competition['high'] & value['low'], priority['cut']), # Граб заважає -> Рубати
        ctrl.Rule(competition['high'] & value['high'], priority['keep']), # Дуб заважає -> Залишити (подумати)
        
        # Середні випадки (Intersection cases)
        ctrl.Rule(vitality['med'] & competition['med'], priority['keep']),
        ctrl.Rule(value['med'], priority['keep']) # Черешня майже завжди залишається
    ]
    
    sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))
    sim.input['vitality'] = v
    sim.input['competition'] = c
    sim.input['value'] = s
    
    try:
        sim.compute()
        return sim.output['priority']
    except:
        return 0.5

if analyze_btn:
    results = []
    for _, row in edited_df.iterrows():
        idx = run_scientific_fuzzy(row['Vitality (0-10)'], row['Competition (0-10)'], species_map[row['Порода']])
        
        # Інтерпретація за точками перетину (0.4 та 0.6 приблизно)
        if idx <= 0.4: status = "🛡️ ОБЕРІГАТИ"
        elif idx <= 0.65: status = "✅ ЗАЛИШИТИ"
        else: status = "🪓 ЗРІЗАТИ"
        
        results.append({"ID": row['ID'], "Порода": row['Порода'].split(" ")[0], "Індекс": idx, "Рішення": status})

    res_df = pd.DataFrame(results)

    with col_res:
        st.subheader("📋 Результати")
        
        def color_rows(row):
            val = row['Індекс']
            if val > 0.65: return ['background-color: #ffcccc'] * len(row)
            elif val <= 0.4: return ['background-color: #ccffcc'] * len(row)
            else: return ['background-color: #e6f3ff'] * len(row)

        st.dataframe(res_df.style.apply(color_rows, axis=1).format({"Індекс": "{:.3f}"}), use_container_width=True)
        
        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            st.write("📊 **Діаграма рішень**")
            counts = res_df['Рішення'].value_counts()
            fig, ax = plt.subplots()
            ax.pie(counts, labels=counts.index, autopct='%1.1f%%', colors=['#99ff99','#66b3ff','#ff9999'])
            st.pyplot(fig)
        with c2:
            st.write("📉 **Статистика**")
            st.bar_chart(counts)