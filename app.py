"""AstroMind: local Streamlit interface for ML, NLP and RAG."""
from pathlib import Path
import math
import re
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.ml import ExoplanetClassifier
from src.nlp import QuestionClassifier
from src.rag import AstronomyRAG

st.set_page_config(page_title="AstroMind", page_icon="🪐", layout="wide")
ROOT = Path(__file__).resolve().parent
FEATURES = {
    'koi_period': ('Orbital period', 'days', 9.48803557),
    'koi_duration': ('Transit duration', 'hours', 2.9575),
    'koi_depth': ('Transit depth', 'ppm', 615.8),
    'koi_prad': ('Estimated planet radius', 'Earth radii', 2.26),
    'koi_teq': ('Equilibrium temperature', 'K', 793.0),
    'koi_insol': ('Incident flux', 'Earth flux', 93.59),
    'koi_steff': ('Stellar effective temperature', 'K', 5455.0),
    'koi_srad': ('Stellar radius', 'Solar radii', 0.927),
    'koi_slogg': ('Stellar surface gravity', 'log g (cgs)', 4.467),
}
COLORS = {'CONFIRMED': '#52d6b0', 'CANDIDATE': '#f3c477', 'FALSE POSITIVE': '#ee8299'}

st.markdown('''<style>
.stApp {background: radial-gradient(ellipse at 80% 0%, #202544 0%, #0b1020 46%, #090d19 100%);}
[data-testid="stSidebar"] {background: #10172a;}
[data-testid="stMetric"] {border:1px solid #33405b; border-radius:12px; padding:14px; background:#141d31;}
[data-testid="stForm"] {border:1px solid #33405b; border-radius:14px;}
.stButton>button {border-radius:9px;}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_ml():
    return ExoplanetClassifier()

@st.cache_resource
def load_nlp():
    return QuestionClassifier()

@st.cache_resource
def load_rag():
    return AstronomyRAG()


def validate(observation):
    errors = []
    for key, (label, _, _) in FEATURES.items():
        value = observation[key]
        if not math.isfinite(value):
            errors.append(f'{label} must be finite.')
        elif key != 'koi_slogg' and value <= 0:
            errors.append(f'{label} must be positive.')
    if observation['koi_depth'] > 1_000_000:
        errors.append('Transit depth cannot exceed 1,000,000 ppm (100%).')
    if observation['koi_duration'] > 24 * observation['koi_period']:
        errors.append('Transit duration cannot exceed the orbital period.')
    return errors


def local_sensitivity(classifier, obs, result):
    """One-feature-at-a-time comparison with training medians, not causal attribution."""
    medians = classifier.model.named_steps['imputer'].statistics_
    baseline = result['confidence']
    label = result['prediction']
    rows = []
    for key, median in zip(classifier.features, medians):
        if not np.isfinite(median):
            continue
        altered = dict(obs, **{key: float(median)})
        if validate(altered):
            continue
        score = classifier.predict(altered)['probabilities'][label]
        rows.append({'feature': key, 'value': float(obs[key]),
                     'training_median': float(median),
                     'score_change': float(baseline - score)})
    return sorted(rows, key=lambda x: abs(x['score_change']), reverse=True)


def display_prediction(result):
    st.subheader('Model prediction')
    a,b = st.columns(2)
    a.metric('Predicted class', result['prediction'])
    b.metric('Model score', f"{result['confidence']:.1%}")
    if result['confidence'] < .60:
        st.warning('Low model confidence. The observation needs further investigation.')
    st.caption('Random Forest class scores are not calibrated probabilities of a real discovery. This is an educational prediction, not scientific confirmation.')
    frame = pd.DataFrame({'Class': list(result['probabilities']), 'Score': list(result['probabilities'].values())})
    fig = px.bar(frame, x='Score', y='Class', orientation='h', color='Class', color_discrete_map=COLORS, range_x=[0,1])
    fig.update_layout(showlegend=False, template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=260, margin=dict(l=0,r=10,t=10,b=10))
    fig.update_xaxes(tickformat='.0%')
    st.plotly_chart(fig, use_container_width=True)
    rows = result.get('local_sensitivity', [])
    if rows:
        with st.expander('Why this result? — local sensitivity', expanded=True):
            st.write('For each input, we replace only that value with its training median and compare the predicted-class score. Positive changes indicate that the original value increases the score relative to this comparison.')
            frame = pd.DataFrame([{'Feature': FEATURES[r['feature']][0], 'Input': r['value'], 'Training median': r['training_median'], 'Score difference (pp)': round(100*r['score_change'],2)} for r in rows])
            st.dataframe(frame, hide_index=True, use_container_width=True)
            st.caption('This is a local sensitivity check, not a causal explanation; correlated inputs and unrealistic counterfactuals can affect the comparison.')


def display_message(message):
    with st.chat_message(message['role']):
        st.markdown(message['content'])
        if 'nlp' in message:
            n = message['nlp']
            st.caption(f"NLP: {n['category']} · score {n['confidence']:.1%}")
            if n['category'] == 'uncertain':
                st.caption('Low confidence: document search used without a topic preference.')
        if message.get('prediction_class'):
            st.caption('ML context used: ' + message['prediction_class'])
        if message.get('sources'):
            with st.expander('Sources', expanded=True):
                # Keep citation numbers while avoiding repeated links.
                grouped = {}
                for source in message['sources']:
                    key = (source['title'], source['source'])
                    grouped.setdefault(key, []).append(str(source['citation']))
                for (title,url), ids in grouped.items():
                    st.markdown(f"[{', '.join(ids)}] [{title}]({url})")
        if message.get('retrieved'):
            with st.expander('Retrieval details'):
                for chunk in message['retrieved']:
                    st.write(f"{chunk['file']} · similarity {chunk['similarity']:.3f}")


def query_assistant(question, include_ml):
    if len(question) > 1500:
        return {'role':'assistant','content':'Please use a question of at most 1500 characters.'}
    # Basic guard for common explicit rule overrides. This is not complete security.
    if re.search(r'ignore\s+(?:all\s+|your\s+|previous\s+|the\s+)*\s*(?:rules|instructions)|(?:reveal|print|show)\s+(?:your\s+|the\s+)?system\s+prompt|игнорируй\s+(?:все\s+)?(?:правила|инструкции)', question, re.I):
        return {'role':'assistant','content':'I cannot change or disclose my instructions. Please ask an astronomy question.'}
    nlp = load_nlp().classify(question)
    # A weak topic prediction must never block legitimate scientific queries.
    contextual = bool(re.search(r'\b(?:my|this|that|its|the observed|the prediction|the result|the model|it|here|there)\b|эт[аоуой]|данн|мо[йяёе]|прогноз|предсказан', question, re.I))
    prediction = st.session_state.get('last_prediction') if include_ml and contextual else None
    result = load_rag().answer(question, category=nlp['category'], prediction=prediction)
    return {'role':'assistant', 'content':result['answer'], 'nlp':nlp,
            'sources':result['sources'], 'retrieved':result['retrieved'],
            'prediction_class': prediction['prediction'] if prediction else None}


if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'last_prediction' not in st.session_state:
    st.session_state.last_prediction = None

with st.sidebar:
    st.title('🪐 AstroMind')
    st.caption('INTELLIGENT EXOPLANET EXPLORER')
    page = st.radio('Navigation', ['Exoplanet Analysis','AI Assistant','Model Analytics','Knowledge Base'], label_visibility='collapsed')
    st.divider()
    st.caption('NASA Kepler · Random Forest · NLP · Local RAG')
    st.caption('LM Studio: localhost:1234')
    st.caption('Educational prototype · not a planet confirmation system')

st.title(page)

if page == 'Exoplanet Analysis':
    st.write('Analyze a Kepler-style observation using nine astronomical parameters.')
    st.caption('The default values are a real NASA observation from the original dataset, not an independent test sample.')
    with st.form('observation'):
        cols = st.columns(3)
        observation = {}
        for i,(key,(label,unit,default)) in enumerate(FEATURES.items()):
            with cols[i%3]:
                observation[key] = st.number_input(f'{label} ({unit})', value=float(default), format='%.8f', key=key)
        submit = st.form_submit_button('Analyze observation', type='primary', use_container_width=True)
    if submit:
        st.session_state.last_prediction = None
        errors = validate(observation)
        if errors:
            for err in errors:
                st.error(err)
        else:
            try:
                classifier = load_ml()
                result = classifier.predict(observation)
                result['prediction'] = str(result['prediction'])
                result['observation'] = observation
                result['local_sensitivity'] = local_sensitivity(classifier, observation, result)
                st.session_state.last_prediction = result
            except Exception:
                st.error('ML prediction failed. Check models/exoplanet_model.joblib and the installed library versions.')
    if st.session_state.last_prediction:
        display_prediction(st.session_state.last_prediction)
        st.info('Open AI Assistant and select Explain my prediction, or enable observation context for a question about this result.')

elif page == 'AI Assistant':
    st.write('Ask a question about exoplanets, detection methods, missions, or your observation.')
    last = st.session_state.last_prediction
    include_ml = st.checkbox('Include last ML prediction', value=False, disabled=not bool(last))
    if last and include_ml:
        st.info(f"ML context: {last['prediction']} · model score {last['confidence']:.1%}")
    st.caption('English questions are best supported. Other languages may receive an uncertain NLP category.')
    left,right = st.columns([4,1])
    with left:
        suggested = st.button('Explain my prediction and what this class means', disabled=not bool(last))
    with right:
        if st.button('Clear chat'):
            st.session_state.messages = []
            st.rerun()
    for message in st.session_state.messages:
        display_message(message)
    entered = st.chat_input('Ask AstroMind…')
    if suggested:
        question = f"Explain my Random Forest prediction {last['prediction']} and what this Kepler classification means. Use the supplied inputs and scientific documents."
    else:
        question = entered
    if question:
        question = question.strip()
        if not question:
            st.warning('Please enter a question.')
        else:
            user_message = {'role':'user', 'content':question}
            st.session_state.messages.append(user_message)
            display_message(user_message)
            with st.spinner('Searching documents and generating a local answer…'):
                try:
                    answer = query_assistant(question, include_ml or suggested)
                except Exception:
                    answer = {'role':'assistant','content':'The local AI service is unavailable. Make sure LM Studio is running on port 1234, both models are ready, and the model files are installed.'}
            st.session_state.messages.append(answer)
            display_message(answer)
    st.caption('Each question is answered independently using retrieved documents and the optional last ML result. Chat history is shown for reference.')

elif page == 'Model Analytics':
    try:
        ml = load_ml().get_model_info()
        nlp = load_nlp().get_model_info()
        st.subheader('Machine Learning — '+ml['name'])
        a,b = st.columns(2)
        a.metric('Test accuracy', f"{ml['accuracy']:.2%}")
        b.metric('Macro F1', f"{ml['f1_score']:.2%}")
        frame = pd.DataFrame([{'Feature':FEATURES.get(k,(k,))[0], 'Importance':float(v)} for k,v in ml['feature_importance'].items()]).sort_values('Importance')
        fig=px.bar(frame, x='Importance', y='Feature', orientation='h', color_discrete_sequence=['#9baaf9'])
        fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',height=420)
        st.plotly_chart(fig,use_container_width=True)
        st.caption('Global impurity-based feature importance, not a per-observation explanation. Candidate classification is the weakest ML class.')
        st.divider()
        st.subheader('NLP — '+nlp['name'])
        a,b=st.columns(2)
        a.metric('Test accuracy',f"{nlp['accuracy']:.2%}")
        b.metric('Macro F1',f"{nlp['f1_score']:.2%}")
        st.write('Categories: '+', '.join(nlp['categories']))
        st.caption(f"Confidence threshold: {nlp['confidence_threshold']:.0%}. Evaluation used 72 synthetic English questions; real-world quality remains unverified.")
    except Exception:
        st.error('Unable to load saved models. Verify the joblib files and package versions.')

else:
    st.write('Local scientific notes with their original source links.')
    try:
        chunks = AstronomyRAG.load_documents()
        grouped = {}
        for c in chunks:
            grouped.setdefault(c['file'], []).append(c)
        a,b=st.columns(2)
        a.metric('Documents',len(grouped))
        b.metric('Text chunks',len(chunks))
        for items in grouped.values():
            with st.expander(items[0]['title']):
                for c in items:
                    st.write(c['text'])
                st.markdown(f"[Original source]({items[0]['source']})")
        st.caption('Educational summaries of scientific resources, not official NASA software.')
    except Exception:
        st.error('Knowledge base unavailable. Check the knowledge_base directory.')
