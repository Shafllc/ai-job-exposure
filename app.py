import json
from collections import Counter

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

st.set_page_config(page_title='AI Job Exposure Explorer', page_icon='🧭', layout='wide')

LABELS = ['exposed', 'augmented', 'resistant']
COLORS = {'exposed': '#C2410C', 'augmented': '#CA8A04', 'resistant': '#0F766E'}
RATING_TEXT = {'can_do': 'AI can do it', 'can_help': 'AI can help', 'needs_person': 'Needs a person'}
CODE = {'D': 'can_do', 'H': 'can_help', 'P': 'needs_person'}
EXAMPLES = ['Accountant', 'Registered Nurse', 'Software Engineer', 'Data Scientist', 'Sales', 'Warehouse',
            'Project Manager', 'Customer Service']

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; max-width: 1200px;}
.hero {background: linear-gradient(135deg, #0F766E 0%, #134E4A 100%); border-radius: 16px;
       padding: 2rem 2.2rem 1.8rem 2.2rem; color: #fff; margin: .6rem 0 1.2rem 0;}
.hero .kicker {text-transform: uppercase; letter-spacing: .08em; font-size: .78rem; opacity: .8; margin: 0;}
.hero h1 {color: #fff; font-size: 2.4rem; margin: .2rem 0 .4rem 0; padding: 0;}
.hero .tag {font-size: 1.08rem; opacity: .92; margin: 0 0 1.2rem 0;}
.hero .question {background: rgba(255,255,255,.12); border-left: 4px solid #FBBF24; border-radius: 8px;
                 padding: .85rem 1.1rem; font-size: 1.12rem; line-height: 1.5; margin: 0;}
.hero .question b {color: #FDE68A;}
.cards {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-bottom: 1.1rem;}
.card {background: #F3F6F8; border-radius: 12px; padding: 1rem 1.2rem; border-top: 4px solid #0F766E;}
.card h4 {margin: 0 0 .35rem 0; font-size: 1.02rem; color: #134E4A; padding: 0;}
.card p {margin: 0; font-size: .95rem; line-height: 1.5; color: #1F2933;}
.steps {display: flex; gap: .6rem; align-items: stretch; margin-bottom: .6rem; flex-wrap: wrap;}
.step {flex: 1; min-width: 180px; border: 1px solid #D9E2E8; border-radius: 10px; padding: .7rem .9rem;
       font-size: .9rem; line-height: 1.4; background: #fff;}
.step b {display: block; color: #0F766E; font-size: .78rem; text-transform: uppercase; letter-spacing: .05em;}
.arrow {align-self: center; color: #94A3B8; font-size: 1.3rem;}
.verdict {border-radius: 12px; padding: 1.1rem 1.3rem; margin: .4rem 0 1rem 0; color: #fff;}
.verdict h3 {margin: 0 0 .3rem 0; color: #fff; font-size: 1.35rem;}
.verdict p {margin: 0; font-size: 1rem; line-height: 1.45;}
.chip {display: inline-block; padding: .15rem .6rem; border-radius: 999px; color: #fff; font-size: .8rem;
       font-weight: 600; margin-right: .3rem;}
.small {color: #5f6b76; font-size: .95rem;}
.stTabs [data-baseweb="tab-list"] {gap: .4rem; border-bottom: 1px solid #D9E2E8;}
.stTabs [data-baseweb="tab"] {font-size: 1rem; padding: .55rem .9rem; border-radius: 8px 8px 0 0;}
.stTabs [aria-selected="true"] {background: #E6F2F1;}
@media (max-width: 800px) {.cards {grid-template-columns: 1fr;} .hero h1 {font-size: 1.8rem;}}
</style>
""", unsafe_allow_html=True)


# ---------------- data ----------------
def parse_tasks(text):
    """Tasks are stored as 'task~D | task~H | task~P' (D = AI can do it, H = AI can help, P = needs a person)."""
    out = []
    for part in str(text).split(' | '):
        task, _, code = part.rpartition('~')
        if task:
            out.append({'task': task.strip(), 'ai': CODE.get(code, '?')})
    return out


@st.cache_data
def load():
    d = 'app_data'
    info = json.load(open(f'{d}/build_info.json'))
    posts = pd.read_csv(f'{d}/labeled_postings.csv')
    posts['company_name'] = posts['company_name'].fillna('Company not listed')
    posts['skills'] = posts['skills'].fillna('')
    posts['role'] = posts['role'].fillna('')
    posts['task_list'] = posts['tasks'].map(parse_tasks)
    posts['score100'] = (posts['exposure_score'] * 100).round().astype(int)
    sectors = pd.read_csv(f'{d}/sector_summary.csv')
    ai_share = pd.read_csv(f'{d}/ai_share_us.csv', parse_dates=['date'])
    levels = pd.read_csv(f'{d}/level_summary.csv')
    checks = json.load(open(f'{d}/validation.json'))
    return info, posts, sectors, ai_share, levels, checks


info, posts, sectors, ai_share, levels, checks = load()


@st.cache_resource
def search_index(n_rows):
    """TF-IDF over each posting's title (counted 3 times), role, sector, skills and task text."""
    task_text = posts['task_list'].map(lambda ts: ' '.join(t['task'] for t in ts))
    docs = ((posts['title'] + ' ') * 3 + posts['role'] + ' ' + posts['sector'].fillna('') + ' '
            + posts['skills'] + ' ' + task_text)
    vec = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), sublinear_tf=True)
    return vec, vec.fit_transform(docs)


VEC, MATRIX = search_index(len(posts))


def ask_model(key, prompt):
    """Send the labeling prompt to Groq and return the parsed JSON. Tries once more if the reply isn't clean JSON."""
    import re
    from groq import Groq
    client = Groq(api_key=key)
    model = info.get('groq_model', info['llm'])
    msgs = [{'role': 'user', 'content': prompt}]
    try:
        reply = client.chat.completions.create(model=model, temperature=0, messages=msgs,
                                               response_format={'type': 'json_object'})
        return json.loads(reply.choices[0].message.content)
    except Exception as e:
        if 'Authentication' in type(e).__name__ or 'RateLimit' in type(e).__name__:
            raise
        reply = client.chat.completions.create(model=model, temperature=0, messages=msgs)
        found = re.search(r'\{.*\}', reply.choices[0].message.content or '', re.S)
        if not found:
            raise ValueError('no JSON in reply')
        return json.loads(found.group(0))


def similar_postings(text, k=20, min_sim=0.08):
    """The k postings most similar to the text, keeping only reasonable matches."""
    sims = linear_kernel(VEC.transform([text]), MATRIX).ravel()
    order = np.argsort(-sims)[:k]
    out = posts.iloc[order].copy()
    out['match'] = sims[order]
    return out[out['match'] >= min_sim]


def percentile(score):
    return int(round((posts['exposure_score'] < score).mean() * 100))


def verdict_card(group):
    """Plain-English summary for a set of postings, colored by its most common label."""
    top = group['label'].value_counts().idxmax()
    if top == 'resistant':
        head, body = 'Mostly hands-on work', ('Most of the work in these postings needs a person on site or face to '
                                             'face. AI is more likely to help with paperwork than to change the core '
                                             'of the job.')
    elif top == 'exposed':
        head, body = 'High AI exposure', ('AI can already do many of the listed tasks. Expect this job to change; '
                                         'the parts that need judgment and people will matter most.')
    else:
        head, body = 'AI is a helper here', ('AI can speed up a good part of this work, but people still do the core '
                                            'of the job. Learning the AI tools used in this field is a smart move.')
    st.markdown(f"<div class='verdict' style='background:{COLORS[top]}'><h3>{head}</h3><p>{body}</p></div>",
                unsafe_allow_html=True)
    return group['exposure_score'].mean()


def color_scale(legend=None):
    return alt.Color('label:N', scale=alt.Scale(domain=[l.title() for l in LABELS],
                                                range=[COLORS[l] for l in LABELS]), legend=legend)


def mix_chart(group, height=150):
    mix = group['label'].value_counts(normalize=True).reindex(LABELS, fill_value=0)
    df = pd.DataFrame({'label': [l.title() for l in mix.index], 'share': (mix.values * 100).round(0)})
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X('share:Q', title='% of postings', scale=alt.Scale(domain=[0, 100])),
        y=alt.Y('label:N', sort=[l.title() for l in LABELS], title=None, axis=alt.Axis(labelOverlap=False, labelPadding=6)),
        color=color_scale(), tooltip=['label', 'share'])
    text = bars.mark_text(align='left', dx=4).encode(text=alt.Text('share:Q', format='.0f'))
    st.altair_chart((bars + text).properties(height=height), width='stretch')


def task_lists(group, n=6):
    """Most common tasks in a group, by AI rating."""
    buckets = {k: Counter() for k in RATING_TEXT}
    for ts in group['task_list']:
        for t in ts:
            if t['ai'] in buckets:
                buckets[t['ai']][t['task']] += 1
    icons = {'can_do': '🤖', 'can_help': '🤝', 'needs_person': '🧑‍🔧'}
    for col, key in zip(st.columns(3), ['can_do', 'can_help', 'needs_person']):
        with col.container(border=True):
            st.markdown(f"**{icons[key]} {RATING_TEXT[key]}**")
            items = [t for t, _ in buckets[key].most_common(n)]
            st.markdown('\n'.join(f'- {t}' for t in items) if items else '_None in these postings_')


def top_skills(group, n=10):
    skills = pd.Series([s.strip().lower().replace('_', ' ') for x in group['skills'] for s in x.split(';') if s.strip()])
    return list(skills.value_counts().head(n).index)


def hiring_note(sector):
    row = sectors[sectors['sector'] == sector]
    if row.empty or pd.isna(row['postings_change_pct'].iloc[0]):
        return
    chg, vs = row['postings_change_pct'].iloc[0], row['vs_market_pts'].iloc[0]
    trend = 'better' if vs > 0 else 'worse'
    st.markdown(f"**Is {sector} still hiring?** Postings changed **{chg:+.0f}%** since {info['trend_measured_from']}, "
                f"**{abs(vs):.0f} points {trend}** than the job market overall (Indeed Hiring Lab).")
    if vs < -10:
        st.caption('This sector is hiring much less than the market. If AI is part of the reason, the most affected '
                   'jobs may be missing from postings, so exposure here could be understated.')


def posting_table(group, show_match=False):
    cols = ['title', 'company_name', 'sector', 'label', 'score100'] + (['match'] if show_match else [])
    t = group[cols].rename(columns={'title': 'Job title', 'company_name': 'Company', 'sector': 'Sector',
                                    'label': 'Label', 'score100': 'AI exposure', 'match': 'Match'})
    t['Label'] = t['Label'].str.title()
    cfg = {'AI exposure': st.column_config.ProgressColumn(min_value=0, max_value=100, format='%d')}
    if show_match:
        cfg['Match'] = st.column_config.ProgressColumn(min_value=0, max_value=1, format='%.2f')
    st.dataframe(t, hide_index=True, width='stretch', column_config=cfg)


def posting_details(group, n=5):
    for _, p in group.head(n).iterrows():
        with st.expander(f"{p['title']} · {p['company_name']} · {p['label'].title()} ({p['score100']}/100)"):
            st.dataframe(pd.DataFrame([{'Task': t['task'], 'AI rating': RATING_TEXT.get(t['ai'], '?')}
                                       for t in p['task_list']]), hide_index=True, width='stretch')
            if p['skills']:
                st.caption('Skills: ' + p['skills'].replace(';', ','))


def summary_block(group, title):
    score = verdict_card(group)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('Postings', len(group), border=True)
    m2.metric('AI exposure score', f'{score * 100:.0f}/100', border=True,
              help='Share of tasks AI can do, plus half of the tasks AI can help with. 0 = none, 100 = all.')
    m3.metric('More exposed than', f'{percentile(score)}% of jobs', border=True,
              help=f"Compared with all {len(posts)} postings in the data.")
    m4.metric('AI named in the duties', f"{group['ai_mention'].isin(['build_ai', 'use_ai_tools']).mean():.0%}",
              border=True, help='The job builds AI or must use AI tools. Company-only mentions are not counted.')
    if len(group) < 5:
        st.warning(f'Only {len(group)} matching postings, so treat this as a rough read, not a result.')
    left, right = st.columns([3, 2])
    with left:
        st.markdown('**Label mix**')
        mix_chart(group)
    with right:
        st.markdown('**Skills employers ask for**')
        skills = top_skills(group)
        st.write(', '.join(skills) if skills else 'No skills listed.')
        hiring_note(group['sector'].value_counts().idxmax())
    st.markdown(f'**What the work looks like in {title}**')
    task_lists(group)


# ---------------- header ----------------
st.markdown("""
<div class="hero">
  <p class="kicker">46-887 Machine Learning for Business Applications · Final project</p>
  <h1>🧭 AI Job Exposure Explorer</h1>
  <p class="tag">See how AI is likely to change a job, task by task, using what real job postings ask people to do.</p>
  <p class="question"><b>The business problem:</b> which jobs, and which parts of them, are most likely to change because
  of AI, and what should job seekers and employers do about it?</p>
</div>
<div class="cards">
  <div class="card"><h4>Why it matters</h4><p>Most of what people hear is headlines like "X% of jobs at risk." That
  doesn't say how a specific role changes or which skills still matter. Meanwhile, the share of US postings that
  mention AI has more than tripled since 2024.</p></div>
  <div class="card"><h4>Who it's for</h4><p>Students and job seekers choosing what to study or apply for, career
  advisors, and HR and workforce planners deciding where to reskill or hire.</p></div>
  <div class="card"><h4>How it helps</h4><p>Look up any job to see which of its tasks AI can do, help with, or must
  leave to people, then compare sectors, check a real posting, and see whether hiring is already shifting.</p></div>
</div>
<div class="steps">
  <div class="step"><b>1 · Real postings</b>300 LinkedIn job postings (Apr 2024)</div><div class="arrow">→</div>
  <div class="step"><b>2 · Task ratings</b>An LLM lists 3–6 tasks per job and rates each one</div><div class="arrow">→</div>
  <div class="step"><b>3 · Label &amp; score</b>Our rule gives Exposed / Augmented / Resistant and a 0–100 score</div><div class="arrow">→</div>
  <div class="step"><b>4 · Hiring trends</b>Joined with Indeed postings data by sector</div>
</div>
""", unsafe_allow_html=True)

st.caption(f"Last built on {info['built_on']} · {info['postings_labeled']:,} LinkedIn postings listed "
           f"{info['postings_listed_from']} to {info['postings_listed_to']} · labeled by "
           f"{info['llm'].split('/')[-1]} (prompt {info['prompt_version']}) · hiring trends from Indeed through "
           f"{info['indeed_data_through']}")

tab_job, tab_sector, tab_check, tab_trust, tab_about = st.tabs(
    ['🔎 Look up a job', '📊 Compare sectors', '📝 Check a job posting', '✅ How reliable is this?', 'ℹ️ About'])

# ---------------- look up a job ----------------
with tab_job:
    st.markdown('Type a job title or field. The app finds the most similar postings in our data and summarizes them.')
    typed = st.text_input('Job title or field', placeholder='e.g. accountant, nurse, data analyst',
                          label_visibility='collapsed')
    pick = st.pills('Or try one', EXAMPLES)
    query = typed.strip() or (pick or '')
    if not query:
        st.subheader(f'Snapshot: all {len(posts)} postings')
        a, b, c = st.columns(3)
        mix = posts['label'].value_counts(normalize=True)
        a.metric('Augmented: AI helps', f"{mix.get('augmented', 0):.0%}", border=True,
                 help='AI mostly helps, or a mix of tasks')
        b.metric('Resistant: mostly hands-on', f"{mix.get('resistant', 0):.0%}", border=True,
                 help='Half or more of the tasks need a person')
        c.metric('Exposed: AI can do most tasks', f"{mix.get('exposed', 0):.1%}", border=True,
                 help='Half or more of the tasks AI can already do')
        big = sectors[sectors['postings'] >= 5].sort_values('avg_exposure_score', ascending=False)
        left, right = st.columns(2)
        with left.container(border=True):
            st.markdown('**Most exposed sectors**')
            for _, r in big.head(5).iterrows():
                st.markdown(f"- {r['sector']}: **{r['avg_exposure_score'] * 100:.0f}/100**")
        with right.container(border=True):
            st.markdown('**Most hands-on sectors**')
            for _, r in big.tail(5).iloc[::-1].iterrows():
                st.markdown(f"- {r['sector']}: **{r['avg_exposure_score'] * 100:.0f}/100**")
        st.caption('Sectors with at least 5 postings. Search for a job above to see its tasks, skills and hiring trend.')
    else:
        found = similar_postings(query)
        if found.empty:
            st.warning(f'No postings in our sample look like "{query}". Try a broader word (for example "engineer" '
                       'or "sales"), or paste a full job description in the **Check a job posting** tab.')
        else:
            st.subheader(f'Jobs like "{query}"')
            summary_block(found, f'jobs like "{query}"')
            st.markdown('**Matching postings**')
            st.caption('Match shows how close each posting is to your search (1 = very close).')
            posting_table(found, show_match=True)
            posting_details(found)

# ---------------- compare sectors ----------------
with tab_sector:
    min_n = st.slider('Only show sectors with at least this many postings', 1, 15, 5)
    s = sectors[sectors['postings'] >= min_n].copy()
    s['Score'] = (s['avg_exposure_score'] * 100).round(0)
    s['label'] = (s[['share_exposed', 'share_augmented', 'share_resistant']].idxmax(axis=1)
                  .str.replace('share_', '').str.title())
    st.subheader('Which sectors are most exposed to AI?')
    bars = alt.Chart(s).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X('Score:Q', title='Average AI exposure score (0-100)'),
        y=alt.Y('sector:N', sort='-x', title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
        color=color_scale(alt.Legend(orient='bottom', title='Most common label')),
        tooltip=['sector', 'postings', 'Score', alt.Tooltip('label:N', title='Most common label')])
    st.altair_chart(bars.properties(height=max(220, 26 * len(s))), width='stretch')

    sector = st.selectbox('Look closer at a sector', s.sort_values('Score', ascending=False)['sector'])
    if sector:
        g = posts[posts['sector'] == sector].sort_values('exposure_score', ascending=False)
        summary_block(g, sector)
        st.markdown('**Postings in this sector**')
        posting_table(g)
        posting_details(g, n=3)

    st.divider()
    st.subheader('Exposure vs. hiring since 2024')
    st.caption(f"Each dot is a sector. Right = more exposed to AI. Below the dashed line = hiring fell more than the "
               f"overall market from {info['trend_measured_from']} to {info['indeed_data_through']}. Sectors in the "
               "bottom right are exposed and hiring less, which is where postings may understate the effect of AI.")
    sc = s.dropna(subset=['vs_market_pts'])
    pts = alt.Chart(sc).mark_circle(opacity=.85).encode(
        x=alt.X('Score:Q', title='AI exposure score (0-100)'),
        y=alt.Y('vs_market_pts:Q', title='Hiring vs. market (points)'),
        size=alt.Size('postings:Q', legend=None, scale=alt.Scale(range=[60, 500])),
        color=color_scale(),
        tooltip=['sector', 'postings', 'Score', alt.Tooltip('vs_market_pts:Q', format='+.0f', title='vs. market')])
    zero = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(strokeDash=[4, 4], color='#9aa5b1').encode(y='y:Q')
    st.altair_chart((zero + pts).properties(height=380), width='stretch')

    st.subheader('Entry-level vs. senior postings')
    lv = levels[levels['postings'] >= 10].melt(
        id_vars=['formatted_experience_level', 'postings'],
        value_vars=['share_exposed', 'share_augmented', 'share_resistant'], var_name='label', value_name='share')
    lv['label'] = lv['label'].str.replace('share_', '').str.title()
    st.altair_chart(alt.Chart(lv).mark_bar().encode(
        x=alt.X('share:Q', title='Share of postings', stack='normalize', axis=alt.Axis(format='%')),
        y=alt.Y('formatted_experience_level:N', title=None),
        color=color_scale(alt.Legend(orient='bottom', title=None)),
        tooltip=['formatted_experience_level', 'label', alt.Tooltip('share:Q', format='.0%')])
        .properties(height=170), width='stretch')
    st.caption('Entry-level postings are more often "resistant": more of their tasks are hands-on or in person. '
               'Levels with fewer than 10 postings are left out.')

# ---------------- check a posting ----------------
with tab_check:
    st.markdown('Paste a job posting to see where it likely falls. The **quick estimate** compares it with similar '
                'postings in our data and works right away. The **full analysis** reads the tasks with the same AI '
                'model we used to label the data.')
    title = st.text_input('Job title (optional)')
    text = st.text_area('Job description', height=220, placeholder='Paste the full job description here')
    if st.button('Check this posting', type='primary'):
        if len(text) < 150:
            st.error('Please paste the full description (at least a few sentences).')
        else:
            near = similar_postings(f'{title} {title} {text}', k=10, min_sim=0.03)
            st.subheader('Quick estimate from similar postings')
            if near.empty:
                st.warning('Nothing in our sample is close enough to compare. Try the full analysis below.')
            else:
                est = np.average(near['exposure_score'], weights=near['match'])
                lab = near.groupby('label')['match'].sum().idxmax()
                st.markdown(f"<span class='chip' style='background:{COLORS[lab]}'>{lab.title()}</span> "
                            f"Estimated AI exposure: **{est * 100:.0f}/100**, based on the {len(near)} closest "
                            "postings (closer postings count more).", unsafe_allow_html=True)
                posting_table(near, show_match=True)

            st.subheader('Full analysis')
            try:
                key = st.secrets['GROQ_API_KEY']
            except Exception:
                key = None
            if not key:
                st.info('The full analysis needs an API key, which is not set up in this deployment. '
                        'The quick estimate above still works.')
            else:
                prompt = info['prompt'].format(sectors=', '.join(info['sectors']), title=title or 'Not given',
                                               description=text[:4000])
                try:
                    with st.spinner('Reading the posting...'):
                        answer = ask_model(key, prompt)
                    tasks = [t for t in answer.get('tasks', []) if t.get('ai') in RATING_TEXT]
                    if not tasks:
                        raise ValueError('no rated tasks')
                    r = [t['ai'] for t in tasks]
                    do, hp, pe = (r.count(x) / len(r) for x in ('can_do', 'can_help', 'needs_person'))
                    lab = 'resistant' if pe >= .5 else 'exposed' if do >= .5 else 'augmented'
                    st.markdown(f"<span class='chip' style='background:{COLORS[lab]}'>{lab.title()}</span> "
                                f"AI exposure: **{(do + .5 * hp) * 100:.0f}/100**", unsafe_allow_html=True)
                    st.dataframe(pd.DataFrame([{'Task': t['task'], 'AI rating': RATING_TEXT[t['ai']]}
                                               for t in tasks]), hide_index=True, width='stretch')
                    st.caption('Skills: ' + ', '.join(answer.get('skills', [])))
                except Exception as e:
                    name = type(e).__name__
                    if 'Authentication' in name or 'Permission' in name:
                        st.error('The API key was rejected. Check GROQ_API_KEY in the app settings on Streamlit Cloud.')
                    elif 'RateLimit' in name:
                        st.error('The free API limit was hit. Wait a minute and try again.')
                    else:
                        st.error(f'The model could not answer this time ({name}). Please try again.')

# ---------------- reliability ----------------
with tab_trust:
    run, stab, hand = checks['llm_run'], checks['stability'], checks['hand_check']
    st.subheader('How far can you trust these labels?')
    st.markdown('We tested the labels three ways. In short, they are a **useful guide, not a final answer**, and the '
                'line between "AI can do this task" and "AI can help with it" is the hardest call.')
    c1, c2, c3 = st.columns(3)
    c1.metric('Same label with a reworded prompt', f"{stab['same_label']:.0%}", border=True,
              help=f"{stab['n']} postings labeled twice with differently worded instructions. "
                   f"Kappa {stab['kappa']:.2f}.")
    c2.metric('Our hand labels vs. a model run', f"{hand['morris_vs_prototype']['agree']:.0%}", border=True,
              help=f"{hand['morris_vs_prototype']['n']} postings labeled by a teammate. "
                   f"Kappa {hand['morris_vs_prototype']['kappa']:.2f}.")
    c3.metric('Simple model vs. LLM (macro F1)', f"{checks['random_forest']['macro_f1']:.2f}", border=True,
              help='A TF-IDF + Random Forest model trained to copy the LLM labels.')
    st.markdown(f"""
- **The model rarely says "exposed."** Only {run['mix']['exposed']:.1%} of the {run['postings']} postings got that label. Our hand labels and an earlier model run put more jobs there, so exposure is probably understated.
- **Wording matters a bit.** With a reworded prompt, most changes were "resistant" becoming "augmented."
- **Writing style did not move the labels much.** Postings full of buzzwords ("dynamic," "fast-paced") got a similar label mix to plain ones.
- **AI mentions are mostly boilerplate.** Only {checks['ai_mentions']['keyword_share']:.1%} of postings mention AI, and {checks['ai_mentions']['of_keyword_hits']['company_only']:.0%} of those are about the company, not the job.
""")
    with st.expander('See the detailed tables'):
        a, b = st.columns(2)
        a.markdown('**Prompt v1 vs. reworded prompt**')
        a.dataframe(pd.DataFrame(stab['table']).T.fillna(0).astype(int), width='stretch')
        b.markdown('**Hand labels (rows) vs. model (columns)**')
        b.dataframe(pd.DataFrame(hand['morris_vs_prototype']['table']).T.fillna(0).astype(int), width='stretch')
        style = {k: v for k, v in checks['style_check'].items() if k != 'daniel_style_counts'}
        st.markdown('**Label mix by writing style**')
        st.dataframe((pd.DataFrame(style).T[LABELS] * 100).round(0).astype(int).astype(str) + '%', width='stretch')
        st.caption(checks['random_forest']['note'])
    st.markdown('**What we would do next:** add short examples of "can do" vs. "can help" tasks to the prompt, '
                'label more postings by hand, and re-run these checks after every model or prompt change.')

# ---------------- about ----------------
with tab_about:
    a, b = st.columns(2)
    with a:
        st.subheader('How a posting gets its label')
        st.markdown("The model lists the job's 3 to 6 main tasks and rates each one. A fixed rule, not the model, "
                    'turns the ratings into a label:')
        for lab, rule in [('resistant', 'Half or more of the tasks need a person'),
                          ('exposed', 'Half or more of the tasks AI can already do'),
                          ('augmented', 'Everything else: AI mostly helps')]:
            st.markdown(f"<span class='chip' style='background:{COLORS[lab]}'>{lab.title()}</span> {rule}",
                        unsafe_allow_html=True)
        st.markdown('A job can be exposed to AI *and* benefit from it; that is what "augmented" captures. The '
                    '**AI exposure score** is the share of tasks AI can do plus half the tasks it can help with.')
    with b:
        st.subheader('AI keeps changing')
        st.markdown(f"Our postings are from {info['postings_listed_from'][:7]}. Since then, the share of US job "
                    'postings that mention AI has kept rising (Indeed Hiring Lab):')
        st.altair_chart(alt.Chart(ai_share).mark_line(color='#0F766E', strokeWidth=2.5).encode(
            x=alt.X('date:T', title=None), y=alt.Y('AI_share_postings:Q', title='% of US postings mentioning AI'))
            .properties(height=220), width='stretch')
    st.subheader('Limits to keep in mind')
    st.markdown("""
- **Selection:** postings only show jobs that are still being hired. If AI already cut some roles, they are missing here, so the most affected jobs can look less exposed.
- **AI-written postings:** many postings are now written with AI tools. We label the tasks, not the wording, and count AI in the job duties separately from AI in company boilerplate.
- **Snapshot:** labels reflect April 2024 postings. A role that looked resistant then may not be today; check the build date at the top.
- **Sample size:** this version uses 300 postings, so small groups are rough. The app warns you when a group is small.
""")
    st.caption('Data: Kaggle "LinkedIn Job Postings (2023-2024)" by arshkon; Indeed Hiring Lab AI Tracker and Job '
               'Postings Index (CC BY 4.0). Team: Muhammad, Morris, Daniel, Brian.')
