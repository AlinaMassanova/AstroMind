"""AstroMind: local Streamlit interface for ML, NLP and RAG."""
from pathlib import Path
import base64
from html import escape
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

# All decorative resources are local. No external fonts, images or services.
ASSETS = ROOT / 'assets'
css = (ASSETS / 'mission-control.css').read_text(encoding='utf-8')
planet_uri = base64.b64encode((ASSETS / 'orbital-world.svg').read_bytes()).decode('ascii')
st.markdown(f'<style>{css} .am-hero-art{{background-image:url("data:image/svg+xml;base64,{planet_uri}")}}</style>', unsafe_allow_html=True)

PAGE_DESIGN = {
    'Exoplanet Analysis': ('01 / OBSERVATION LAB', 'Discover the', 'unseen.', 'Decode the signals of distant worlds with a machine learning model trained on NASA Kepler observations.', ('NASA KEPLER', 'RANDOM FOREST', '9 INPUTS')),
    'AI Assistant': ('02 / SCIENCE COPILOT', 'Ask the', 'universe.', 'Explore the science of exoplanets. Grounded answers, transparent sources and optional observation context.', ('LOCAL AI', 'RAG', 'SCIENTIFIC SOURCES')),
    'Model Analytics': ('03 / MODEL INTELLIGENCE', 'Beyond the', 'prediction.', 'Explore the evidence behind AstroMind: independent test metrics, feature importance and NLP performance.', ('HELD-OUT TESTS', 'MODEL METRICS', 'EXPLAINABILITY')),
    'Knowledge Base': ('04 / SCIENCE ARCHIVE', 'A library of', 'distant worlds.', 'Explore the scientific notes that power the assistant, and follow each reference to its original source.', ('NASA RESOURCES', 'SEMANTIC SEARCH', 'LOCAL DOCUMENTS')),
}
NAV_LABELS = {'Exoplanet Analysis':'01  ·  Exoplanet Analysis', 'AI Assistant':'02  ·  AI Assistant', 'Model Analytics':'03  ·  Model Analytics', 'Knowledge Base':'04  ·  Knowledge Base'}


def hero(page):
    kicker, title, accent, description, tags = PAGE_DESIGN[page]
    tag_html = ''.join(f'<span class="am-tag">{tag}</span>' for tag in tags)
    st.markdown(f'<div class="am-hero"><div class="am-hero-art" aria-hidden="true"></div><div class="am-hero-copy"><div class="am-kicker">{kicker}</div><h1>{title}<br><span>{accent}</span></h1><p>{description}</p><div class="am-tags">{tag_html}</div></div><div class="am-coordinates" aria-hidden="true">ASTROMIND / DEEP SPACE SERIES</div></div>', unsafe_allow_html=True)


def strip(items):
    content = ''.join(f'<div class="am-mini"><i aria-hidden="true">{symbol}</i><div><strong>{value}</strong><small>{label}</small></div></div>' for symbol, value, label in items)
    st.markdown(f'<div class="am-strip">{content}</div>', unsafe_allow_html=True)


def section(number, title, description):
    st.markdown(f'<div class="am-section"><span class="am-num">{number}</span><div><h2>{title}</h2><p>{description}</p></div></div>', unsafe_allow_html=True)


def style_chart(fig, height=300):
    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=height,
                      font=dict(family='Arial, sans-serif', size=12, color='#c3cee8'), margin=dict(l=12,r=40,t=24,b=24),
                      hoverlabel=dict(bgcolor='#1e2a45', font_color='#f0f3ff'), bargap=.36)
    fig.update_xaxes(gridcolor='rgba(157,174,224,.13)', zerolinecolor='rgba(157,174,224,.20)', title=None)
    fig.update_yaxes(showgrid=False, title=None, automargin=True)
    return fig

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
    section('02', 'Observation results', 'Class scores from the trained Random Forest')
    label = escape(str(result['prediction']))
    score = max(0.0, min(1.0, float(result['confidence'])))
    color = COLORS.get(result['prediction'], '#a89bff')
    st.markdown(f'<div class="am-result" style="--score-color:{color};--score:{score:.1%}"><div><div class="am-kicker">MODEL PREDICTION</div><h2>{label}</h2><p>Statistical catalog classification · Random Forest ensemble</p></div><div class="am-gauge"><div class="am-gauge-inner"><strong>{score:.1%}</strong><small>MODEL SCORE</small></div></div></div>', unsafe_allow_html=True)
    if result['confidence'] < .60:
        st.warning('Low model confidence. The observation needs further investigation.')
    st.caption('Random Forest class scores are not calibrated probabilities of a real discovery. This is an educational prediction, not scientific confirmation.')
    frame = pd.DataFrame({'Class': list(result['probabilities']), 'Score': list(result['probabilities'].values())})
    fig = px.bar(frame, x='Score', y='Class', orientation='h', color='Class', color_discrete_map=COLORS, range_x=[0,1])
    style_chart(fig, 255)
    fig.update_layout(showlegend=False)
    fig.update_traces(texttemplate='%{x:.1%}', textposition='outside', cliponaxis=False)
    fig.update_xaxes(tickformat='.0%', range=[0,1.13])
    st.plotly_chart(fig, use_container_width=True)
    rows = result.get('local_sensitivity', [])
    if rows:
        with st.expander('Why this result? — local sensitivity', expanded=True):
            st.write('For each input, we replace only that value with its training median and compare the predicted-class score. Positive changes indicate that the original value increases the score relative to this comparison.')
            frame = pd.DataFrame([{'Feature': FEATURES[r['feature']][0], 'Input': r['value'], 'Training median': r['training_median'], 'Score difference (pp)': round(100*r['score_change'],2)} for r in rows])
            st.dataframe(frame, hide_index=True, use_container_width=True)
            st.caption('This is a local sensitivity check, not a causal explanation; correlated inputs and unrealistic counterfactuals can affect the comparison.')


def display_message(message):
    with st.chat_message(message['role'], avatar="🪐" if message['role'] == "assistant" else None):
        st.markdown(message['content'])
        if 'nlp' in message:
            n = message['nlp']
            category = escape(str(n['category']))
            st.markdown(f'<span class="am-chip">NLP · {category} · {n["confidence"]:.1%}</span>', unsafe_allow_html=True)
            if n['category'] == 'uncertain':
                st.caption('Low confidence: document search used without a topic preference.')
        if message.get('prediction_class'):
            label = escape(str(message['prediction_class']))
            st.markdown(f'<span class="am-chip cyan">ML context · {label}</span>', unsafe_allow_html=True)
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
    st.markdown('<div class="am-brand"><div class="am-logo"><svg width="34" height="34" viewBox="0 0 40 40" fill="none" aria-hidden="true"><circle cx="20" cy="20" r="10" fill="#a99bff"/><ellipse cx="20" cy="20" rx="18" ry="6" transform="rotate(-30 20 20)" stroke="#dce5ff" stroke-width="1.8"/><circle cx="31" cy="8" r="2" fill="#74e3ec"/></svg></div><div><strong>AstroMind</strong><small>MISSION CONTROL</small></div></div><div class="am-navlabel">Workspace</div>', unsafe_allow_html=True)
    page = st.radio('Navigation', list(PAGE_DESIGN), format_func=NAV_LABELS.get, label_visibility='collapsed')
    st.markdown('<div class="am-sidebox"><h4>SCIENCE STACK</h4><div class="am-side-row"><span>Prediction</span><b>Random Forest</b></div><div class="am-side-row"><span>Text analysis</span><b>TF-IDF + LR</b></div><div class="am-side-row"><span>Generation</span><b>Qwen3 8B</b></div><div class="am-side-row"><span>Embeddings</span><b>Nomic v1.5</b></div></div><div class="am-sidebox"><h4><span class="am-dot"></span>LOCAL AI SETUP</h4><div class="am-side-row"><span>LM Studio</span><b>localhost:1234</b></div><div class="am-side-note">Educational prototype. Statistical predictions are not scientific planet confirmation.</div></div>', unsafe_allow_html=True)

hero(page)

if page == 'Exoplanet Analysis':
    strip([('◉','9,564','NASA Kepler records'), ('⌁','9 features','Observation parameters'), ('✦','3 classes','Possible catalog labels')])
    section('01', 'Observation parameters', 'Enter the physical properties of a Kepler-style signal.')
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
    elif not submit:
        st.markdown('<div class="am-empty"><strong>Ready for exploration.</strong><p>Analyze an observation to unlock its predicted class, class scores and local sensitivity analysis.</p></div>', unsafe_allow_html=True)

elif page == 'AI Assistant':
    section('01', 'Science conversation', 'Ask about astronomy or connect the previous ML prediction.')
    last = st.session_state.last_prediction
    include_ml = st.checkbox('Include last ML prediction', value=False, disabled=not bool(last))
    if last and include_ml:
        st.info(f"ML context: {last['prediction']} · model score {last['confidence']:.1%}")
    st.caption('English questions are best supported. Other languages may receive an uncertain NLP category.')
    left,right = st.columns([4,1])
    with left:
        suggested = st.button('Explain my prediction and what this class means', disabled=not bool(last), type='primary', use_container_width=True)
    with right:
        if st.button('Clear chat', use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    if not st.session_state.messages:
        st.markdown('<div class="am-empty"><strong>Start with a question.</strong><p>How does the transit method work? · What is the habitable zone? · What does a false positive mean?</p></div>', unsafe_allow_html=True)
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
        section('01', 'Machine learning', escape(str(ml['name'])) + ' · independent holdout evaluation')
        a,b = st.columns(2)
        a.metric('Test accuracy', f"{ml['accuracy']:.2%}")
        b.metric('Macro F1', f"{ml['f1_score']:.2%}")
        frame = pd.DataFrame([{'Feature':FEATURES.get(k,(k,))[0], 'Importance':float(v)} for k,v in ml['feature_importance'].items()]).sort_values('Importance')
        fig=px.bar(frame, x='Importance', y='Feature', orientation='h', color_discrete_sequence=['#9baaf9'])
        style_chart(fig, 440)
        fig.update_traces(marker=dict(color=frame['Importance'], colorscale=[[0,'#565a9c'],[1,'#b3a5ff']], showscale=False), texttemplate='%{x:.1%}', textposition='outside', cliponaxis=False)
        fig.update_xaxes(tickformat='.0%', range=[0, max(float(frame['Importance'].max())*1.24, .01)])
        st.plotly_chart(fig,use_container_width=True)
        st.caption('Global impurity-based feature importance, not a per-observation explanation. Candidate classification is the weakest ML class.')
        st.divider()
        section('02', 'Natural language processing', escape(str(nlp['name'])) + ' · held-out evaluation')
        a,b=st.columns(2)
        a.metric('Test accuracy',f"{nlp['accuracy']:.2%}")
        b.metric('Macro F1',f"{nlp['f1_score']:.2%}")
        st.markdown('**Question categories**')
        chips = ''.join(f'<span class="am-chip">{escape(str(category).replace("_", " "))}</span>' for category in nlp['categories'])
        st.markdown(chips, unsafe_allow_html=True)
        st.caption(f"Confidence threshold: {nlp['confidence_threshold']:.0%}. Evaluation used 72 synthetic English questions; real-world quality remains unverified.")
    except Exception:
        st.error('Unable to load saved models. Verify the joblib files and package versions.')

else:
    section('01', 'Document collection', 'Local scientific notes with original source links.')
    try:
        chunks = AstronomyRAG.load_documents()
        grouped = {}
        for c in chunks:
            grouped.setdefault(c['file'], []).append(c)
        a,b=st.columns(2)
        a.metric('Documents',len(grouped))
        b.metric('Text chunks',len(chunks))
        for items in grouped.values():
            with st.expander('◈  ' + items[0]['title']):
                st.caption('Topic: ' + items[0]['category'].replace('_', ' ') + f" · {len(items)} text chunk(s)")
                for c in items:
                    st.write(c['text'])
                st.markdown(f"[Original source]({items[0]['source']})")
        st.caption('Educational summaries of scientific resources, not official NASA software.')
    except Exception:
        st.error('Knowledge base unavailable. Check the knowledge_base directory.')


if page != 'AI Assistant':
    st.markdown('<div class="am-footer"><span>ASTROMIND / INTELLIGENT EXOPLANET EXPLORER</span><span>ML · NLP · LOCAL RAG</span></div>', unsafe_allow_html=True)
