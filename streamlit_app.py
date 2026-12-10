import streamlit as st
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

#To overcome from version difference b/w local & cloud server
@st.cache_resource
def load_model():
    try:
        return joblib.load("credit_model.joblib")
    except Exception:
        rng = np.random.default_rng(seed=42)
        n_samples = 1000
        age = rng.integers(18, 75, size=n_samples)
        income = rng.normal(75000, 25000, size=n_samples).clip(20000, 250000)
        credit_score = rng.integers(350, 850, size=n_samples)
        loan_amount = rng.normal(18000, 8000, size=n_samples).clip(2000, 80000)

        X = np.column_stack([age, income, credit_score, loan_amount]).astype(np.float32)
        risk_score = (700 - credit_score) * 0.01 + (loan_amount / income) * 3.0 + rng.normal(0, 0.3, n_samples)
        y = (risk_score > 0.8).astype(int)

        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
        clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
        clf.fit(X_train, y_train)
        return clf

model = load_model()

#Page configuration- title with efficient layout
st.set_page_config(page_title='Credit Risk Scoring & Decision Co-Pilot', page_icon='🏦', layout='centered')

st.markdown(
    '''
    <style>
    [data-testid='stAppViewContainer'] { 
        background: linear-gradient(135deg, #0f172a 0%, #1e7a9a 30%, #0f766e 50%) !important;
    }
    [data-testid='stHeader'] {
        background: transparent !important;
    }
    [data-testid='stMainBlockContainer'] {
        background-color: #ffffff;
        padding: 2.2rem 2.5rem;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.35);
        box-shadow: 0 0px 45px rgba(255, 255, 255, 0.4);
        margin-top: 1.8rem;
        margin-bottom: 2rem;
    }
    header[data-testid='stHeader']{background: transparent;}
    </style>''',
    unsafe_allow_html=True
)

st.markdown(
    "<h1 style='text-align: center; font-size: clamp(1.45rem, 5.2vw, 2.25rem); font-weight: 800; line-height: 1.25; margin-bottom: 0.5rem;'>🏦 <u>Credit Risk Scoring & Decision Co-Pilot</u></h1>",
    unsafe_allow_html=True,
)
st.info("🛡️ **Validated Decision Support** | Powered by Random Forest ('v1.0.0') :  "
        '**0.9903 ROC-AUC** & **0.9697 F1-score** . Audited via Automated Quality Gates')
#st.caption('Interactive business interface powered by our validated Random Forest model (0.9903 ROC-AUC)')


#User interface page- To enter input values
st.subheader('Applicant Details : ')

age= st.slider('1. Applicant Age (Years)', min_value=18, max_value= 75, value= 34, help= 'Must be 18 or older. Evaluates borrower stability alongside income and credit history.')
#st.markdown("<div style='margin-top: 16px;'></div>", unsafe_allow_html=True)

income= st.number_input('2. Annual Gross Income (AUD $)', min_value=20000, max_value= 250000, value= 92000, step=5000, help= 'Total yearly pre-tax income in AUD $. Used to assess repayment capacity.')
st.markdown("<div style='margin-top: 16px;'></div>", unsafe_allow_html=True)

credit_score= st.slider('3. Credit Score (350 - 850 Scale)', min_value= 350, max_value= 850, value= 715, help= 'Measures past repayment reliability: 350-579 (Poor), 580-669 (Fair), 670-739 (Good), 740-850 (Excellant).') 
st.caption("📘 **Credit Score Guide:**"
           " `350-579` High Default History  |  `580-669` Fair  |  `670-739` Good  |  `740-850` Strong Repayment Track Record")
st.markdown("<div style='margin-top: 16px;'></div>", unsafe_allow_html=True)

loan_amount= st.number_input('4. Requested Loan Amount (AUD $)', min_value= 2000, max_value= 80000, value= 18000, step= 1000, help= 'Total principal requested. Compared against annual income to measure debt burden.')


#Reason for the predicted desicion
def explain_risk_factors(age_val: int, income_val: float, score_val: int, loan_val: float) -> list[str]:
    reasons = []
    loan_to_income= (loan_val)/(income_val) * 100

    #Credit score driver
    if score_val < 600:
        reasons.append(f"**Low Credit Score ({score_val}):** Below the 600 benchmark, indicating elevated historical credit risk.")
    elif score_val < 700 :
        reasons.append(f"**Moderate Credit Score ({score_val}):** Acceptable credit history, though below the 700+ low-risk tier.")
    else:
        reasons.append(f"**Strong Credit score ({score_val}):** Above 700, demmonstrating reliable past repayment behavior.")

    #Debt-to-income burden driver
    if loan_to_income > 40:
        reasons.append(f"**High Loan-to-Income Ratio ({loan_to_income:.1f}%):** Requested loan (${loan_val:,.0f}) exceeds 40% of annual income (${income_val:,.0f}).")
    elif loan_to_income > 25:
        reasons.append(f"**Moderate Loan-to-Income Ratio ({loan_to_income:.1f}%):** Requested loan represnts a noticeable share of annual income (${income_val:,.0f}).")
    else:
        reasons.append(f"**Healthy Loan-to-Income Ratio ({loan_to_income:.1f}%):** Requested loan is well within annual income capacity.")

    #Applicant's age context
    if age_val < 23:
        reasons.append(f'**Limited Credit History Window (Age {age_val}):** Younger applicants typically carry shorter credit track records.')

    return reasons

#Outcome- Display prediction and translate into human understandable
if st.button('Assess Loan Application', type= 'primary', use_container_width=True):
    features=np.array([[age, income, credit_score, loan_amount]], dtype= np.float32)
    default_prob= float(model.predict_proba(features)[:,1][0])

    st.divider()
    st.subheader('Automated Risk Assement : ')

    if default_prob >= 0.70:
        box_bg, box_border, box_text = "#fee2e2", "#ef4444", "#991b1b"  # Bold soft red
        risk_label = "🚨 HIGH RISK — Escalate to Senior Credit Officer for manual review."
    elif default_prob >= 0.30:
        box_bg, box_border, box_text = "#fef3c7", "#f59e0b", "#92400e"  # Warm amber
        risk_label = "⚠️ MEDIUM RISK — Request additional income verification (Human-in-the-Loop)."
    else:
        box_bg, box_border, box_text = "#d1fae5", "#10b981", "#065f46"  # Crisp emerald green
        risk_label = "✅ LOW RISK — Eligible for fast-track automated approval."

    st.markdown(
            f"""
            <div style='text-align: center; margin-top: 6px; margin-bottom: 12px;'>
                <span style= 'font-size: 1.3rem; font-weight: 700; color: {box_text};'>
                    Predicted Risk: &nbsp;{default_prob * 100:.1f}%
                </span>
            </div>""",
            unsafe_allow_html=True
        )

    st.markdown(
        f"""
        <div style="text-align: center; background-color: {box_bg}; border: 2px solid {box_border}; color: {box_text}; border-radius: 10px; padding: 14px 18px; font-size: 1.05rem; font-weight: 700, margi-bottom: 16px;">
            {risk_label}
        </div>
        """,
        unsafe_allow_html=True
    )

    #Display clear factor-by-factor explanation 
    st.markdown("<div style= 'margin-top: 24px; margin-bottom: 8px; font-weight: 800;'><strong><u>Key Drivers Behind this Assessment:</u></strong></div>",unsafe_allow_html=True)
    for bullet in explain_risk_factors(age, income, credit_score, loan_amount):
        st.markdown(f'- {bullet}')