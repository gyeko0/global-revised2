"""
📰 미디어 비교 분석 대시보드
같은 키워드를 두 미디어가 어떻게 다르게 보도하는지 비교 분석합니다.
"""

import html as _html
import re
import io
import datetime
from collections import Counter

import requests
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup
from textblob import TextBlob
from wordcloud import WordCloud
from urllib.parse import quote
from dateutil import parser as dateutil_parser

# ─────────────────────────────────────────
# 설정 상수
# ─────────────────────────────────────────

MEDIA_DOMAINS = {
    "BBC":             "bbc.com",
    "Al Jazeera":      "aljazeera.com",
    "Reuters":         "reuters.com",
    "CNN":             "cnn.com",
    "The Guardian":    "theguardian.com",
    "NY Times":        "nytimes.com",
    "Washington Post": "washingtonpost.com",
    "Fox News":        "foxnews.com",
    "Deutsche Welle":  "dw.com",
    "France 24":       "france24.com",
}

# 감성 한국어 라벨 매핑
SENTIMENT_KO = {
    "Positive": "긍정",
    "Negative": "부정",
    "Neutral":  "중립",
}

# 감성 필터 역방향 매핑
FILTER_MAP = {"전체": None, "긍정": "Positive", "부정": "Negative", "중립": "Neutral"}

# 감성 이모지
SENTIMENT_EMOJI = {"Positive": "😊", "Negative": "😟", "Neutral": "😐"}

# 감성 색상
SENTIMENT_COLORS = {"긍정": "#2ecc71", "부정": "#e74c3c", "중립": "#95a5a6"}

# 기본 불용어 세트
BASE_STOPWORDS = {
    # 영어 문법어
    "the","a","an","is","in","of","to","and","for","that","this","it",
    "as","at","on","with","by","are","was","be","been","has","have",
    "had","do","does","did","will","would","could","should","from",
    "or","but","not","its","he","she","they","we","you","i","his",
    "her","their","more","also","up","out","about","after","into",
    "over","s","new","says","said","one","two","three","us","who",
    "what","how","when","where","than","so","if","all","no","say",
    "just","can","get","got","being","our","which","there","were",
    "then","your","my","any","may","each","between","through",
    "these","those","such","even","back","well","now","still",
    "last","while","too","very","only","much","many","most",
    # HTML 태그명
    "html","head","body","div","span","table","tbody","thead",
    "tfoot","tr","td","th","ul","ol","li","nav","header","footer",
    "main","section","article","aside","form","input","button",
    "label","select","option","img","script","style","link","meta",
    "iframe","embed","object","param","video","audio","source",
    "canvas","svg","path","rect","circle","text","tspan","pre",
    "code","blockquote","figure","figcaption","strong","small",
    "mark","abbr","cite","time","data","src","alt",
    # HTML 속성명
    "href","rel","type","name","class","target","width","height",
    "align","valign","border","cellpadding","cellspacing",
    "colspan","rowspan","bgcolor","style","onclick","onload",
    # CSS 속성·값
    "color","font","size","face","bold","italic","normal","none",
    "block","inline","flex","grid","auto","solid","hidden",
    "visible","scroll","pointer","cursor","margin","padding",
    "display","position","absolute","relative","background",
    "transparent","inherit","important",
    # HTML 엔티티 잔재
    "nbsp","amp","quot","apos","lt","gt","lte","gte",
    "ndash","mdash","laquo","raquo","ldquo","rdquo",
    "hellip","rsquo","lsquo","bull","middot","copy",
    "reg","trade","euro","pound","yen","cent",
    # RSS·URL 노이즈
    "rss","xml","feed","atom","google","news","articles","article",
    "read","more","full","story","click","here",
    "com","www","http","https","utm","via","per","net","org",
    # 뉴스 공통 반복 단어
    "report","reported","reporting","reports","according",
    "told","added","noted","stated","announced","officials",
    "government","people","world","including",
}


# ─────────────────────────────────────────
# 헬퍼 함수
# ─────────────────────────────────────────

def get_stopwords(keyword: str, media_names: list = None) -> set:
    """키워드와 미디어명을 불용어에 추가한 세트 반환"""
    extra = set(keyword.lower().split())
    media_tokens = set()
    if media_names:
        for name in media_names:
            media_tokens.update(re.findall(r"[a-zA-Z]+", name.lower()))
            domain = MEDIA_DOMAINS.get(name, "")
            media_tokens.update(re.findall(r"[a-zA-Z]+", domain.lower()))
    return BASE_STOPWORDS | extra | media_tokens


def clean_description(desc_t) -> str:
    """description HTML에서 순수 텍스트 추출 (5단계 파이프라인)"""
    raw = str(desc_t)
    raw = re.sub(r"<[^>]+>", " ", raw)           # 1) 태그+속성값 통째로 제거
    raw = _html.unescape(raw)                     # 2) &nbsp; &amp; 등 엔티티 디코딩
    raw = re.sub(r"&[a-zA-Z]{2,10};", " ", raw)  # 3) 잔여 엔티티 제거
    raw = re.sub(r"https?://\S+", " ", raw)       # 4) URL 제거
    raw = re.sub(r"\s+", " ", raw).strip()        # 5) 공백 정리
    return raw[:400]


def extract_word_freq(texts: list, stopwords: set) -> Counter:
    """텍스트 리스트에서 단어 빈도 Counter 반환 (HTML 노이즈 완전 제거)"""
    all_words = []
    for text in texts:
        t = str(text)
        t = re.sub(r"<[^>]+>", " ", t)            # HTML 태그+속성값 제거
        t = _html.unescape(t)                       # 엔티티 디코딩
        t = re.sub(r"&[a-zA-Z]{2,10};", " ", t)   # 잔여 엔티티 제거
        t = re.sub(r"https?://\S+", " ", t)         # URL 제거
        t = re.sub(r"www\.\S+", " ", t)
        words = re.findall(r"\b[a-zA-Z]{3,}\b", t.lower())
        all_words.extend([w for w in words if w not in stopwords])
    return Counter(all_words)


def get_sentiment(text: str) -> tuple:
    """TextBlob으로 감성 분석, (label, polarity) 반환"""
    try:
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        if polarity > 0.05:
            return "Positive", polarity
        elif polarity < -0.05:
            return "Negative", polarity
        else:
            return "Neutral", polarity
    except Exception:
        return "Neutral", 0.0


@st.cache_data(ttl=1800)
def fetch_articles(keyword: str, media: str) -> pd.DataFrame:
    """Google News RSS에서 기사 수집 및 파싱 (30분 캐시)"""
    domain = MEDIA_DOMAINS.get(media, "")
    encoded = quote(f"{keyword} site:{domain}")
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en&gl=US&ceid=US:en"

    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.content, "lxml-xml")
        items = soup.find_all("item")

        rows = []
        for item in items:
            # 제목
            title_t = item.find("title")
            title = title_t.get_text(strip=True) if title_t else ""

            # 날짜
            pub_t = item.find("pubDate")
            try:
                pub_date = dateutil_parser.parse(pub_t.get_text(strip=True)) if pub_t else datetime.datetime.today()
            except Exception:
                pub_date = datetime.datetime.today()

            # 요약 — 5단계 파이프라인 적용
            desc_t = item.find("description")
            desc = clean_description(desc_t) if desc_t else ""

            # 출처
            source_t = item.find("source")
            source = source_t.get_text(strip=True) if source_t else media

            # 감성 분석
            sentiment_label, polarity = get_sentiment(f"{title} {desc}")

            rows.append({
                "title":     title,
                "date":      pub_date.date(),
                "desc":      desc,
                "source":    source,
                "sentiment": sentiment_label,
                "polarity":  round(polarity, 4),
                "media":     media,
            })

        return pd.DataFrame(rows)

    except Exception as e:
        st.warning(f"⚠️ {media} 기사를 가져오는 중 오류가 발생했습니다: {e}")
        return pd.DataFrame()


def apply_date_filter(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """최근 N일 필터 적용"""
    if df.empty:
        return df
    cutoff = datetime.date.today() - datetime.timedelta(days=days)
    return df[df["date"] >= cutoff].copy()


def sentiment_badge(label: str) -> str:
    """감성 라벨을 한국어 뱃지로 변환"""
    emoji = SENTIMENT_EMOJI.get(label, "")
    ko = SENTIMENT_KO.get(label, label)
    return f"{emoji} {ko}"


def make_wordcloud(freq: Counter, colormap: str) -> plt.Figure:
    """워드클라우드 Figure 생성"""
    if not freq:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "데이터 없음", ha="center", va="center", fontsize=16)
        ax.axis("off")
        return fig

    wc = WordCloud(
        width=700, height=350,
        background_color="white",
        colormap=colormap,
        max_words=60,
        prefer_horizontal=0.9,
        collocations=False,
    ).generate_from_frequencies(dict(freq))

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


def generate_report_text(keyword, m1, m2, df1, df2, freq1, freq2) -> str:
    """영어 다운로드용 리포트 텍스트 생성"""
    today = datetime.date.today().strftime("%Y-%m-%d")
    n1, n2 = len(df1), len(df2)
    avg1 = round(df1["polarity"].mean(), 3) if not df1.empty else 0
    avg2 = round(df2["polarity"].mean(), 3) if not df2.empty else 0
    top1 = [w for w, _ in freq1.most_common(3)]
    top2 = [w for w, _ in freq2.most_common(3)]

    lines = [
        "=" * 60,
        "MEDIA COMPARISON ANALYSIS REPORT",
        "=" * 60,
        f"Keyword: {keyword}",
        f"Date: {today}",
        f"Media 1: {m1} | Media 2: {m2}",
        "",
        f"[{m1}]",
        f"  Articles collected: {n1}",
        f"  Average sentiment score: {avg1}",
        f"  Top words: {', '.join(top1)}",
        "",
        f"[{m2}]",
        f"  Articles collected: {n2}",
        f"  Average sentiment score: {avg2}",
        f"  Top words: {', '.join(top2)}",
        "",
        "=" * 60,
    ]
    return "\n".join(lines)


# ─────────────────────────────────────────
# 페이지 설정
# ─────────────────────────────────────────

st.set_page_config(
    page_title="미디어 비교 분석 대시보드",
    page_icon="📰",
    layout="wide",
)

# 커스텀 CSS
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 12px 16px;
        border-left: 4px solid #3498db;
        margin-bottom: 8px;
    }
    .article-card {
        background: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .article-title {
        font-weight: 600;
        font-size: 0.95rem;
        color: #1a1a2e;
        line-height: 1.4;
    }
    .article-meta {
        font-size: 0.78rem;
        color: #888;
        margin-top: 4px;
    }
    .article-desc {
        font-size: 0.85rem;
        color: #444;
        margin-top: 6px;
        line-height: 1.5;
    }
    .insight-box {
        background: #eaf4fb;
        border-left: 4px solid #2980b9;
        border-radius: 6px;
        padding: 10px 14px;
        font-size: 0.9rem;
    }
    h1 { font-size: 1.8rem !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# 사이드바
# ─────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🕐 최근 검색 기록")
    if "history" not in st.session_state:
        st.session_state.history = []

    if st.session_state.history:
        for h in st.session_state.history[-5:][::-1]:
            if st.button(f"🔁 {h['keyword']} ({h['m1']} vs {h['m2']})", key=str(h)):
                st.session_state["_keyword"]  = h["keyword"]
                st.session_state["_media1"]   = h["m1"]
                st.session_state["_media2"]   = h["m2"]
                st.session_state["_run"]      = True
    else:
        st.caption("아직 검색 기록이 없습니다.")

    st.divider()
    st.markdown("## 📅 날짜 필터")
    date_filter_days = st.slider("최근 N일", min_value=1, max_value=90, value=30, step=1)

    st.markdown("## 🔢 최소 기사 수")
    min_articles = st.slider("최소 기사 수", min_value=1, max_value=20, value=3, step=1)

    st.divider()
    st.markdown("## 📌 앱 소개")
    st.caption("데이터 출처: Google News RSS")
    st.caption("감성 분석: TextBlob")
    st.caption("제작: Streamlit")
    st.caption("캐시 갱신: 30분마다")


# ─────────────────────────────────────────
# 메인 헤더
# ─────────────────────────────────────────

st.title("📰 같은 사건, 두 미디어는 어떻게 다르게 보도할까?")
st.markdown("검색어를 입력하고 두 미디어를 선택하면 보도 방식의 차이를 분석해드립니다.")
st.divider()


# ─────────────────────────────────────────
# 검색 영역
# ─────────────────────────────────────────

media_list = list(MEDIA_DOMAINS.keys())

col1, col2, col3, col4 = st.columns([3, 2, 2, 1])

with col1:
    keyword_input = st.text_input(
        "🔍 검색어",
        placeholder="예: Gaza, AI regulation, climate",
        value=st.session_state.get("_keyword", ""),
        key="keyword_widget",
    )

with col2:
    m1_default = st.session_state.get("_media1", media_list[0])
    m1_idx = media_list.index(m1_default) if m1_default in media_list else 0
    media1_input = st.selectbox("📺 미디어 1", media_list, index=m1_idx, key="m1_widget")

with col3:
    m2_default = st.session_state.get("_media2", media_list[1])
    m2_idx = media_list.index(m2_default) if m2_default in media_list else 1
    media2_input = st.selectbox("📺 미디어 2", media_list, index=m2_idx, key="m2_widget")

with col4:
    st.markdown("<br>", unsafe_allow_html=True)
    run_button = st.button("🔍 비교 분석", use_container_width=True, type="primary")

# 사이드바 기록 클릭으로 자동 실행
if st.session_state.get("_run"):
    st.session_state["_run"] = False
    run_button = True


# ─────────────────────────────────────────
# 유효성 검사 및 실행
# ─────────────────────────────────────────

KEYWORD = keyword_input.strip()
M1 = media1_input
M2 = media2_input

if not run_button and not KEYWORD:
    st.info("👆 검색어를 입력하고 미디어 2개를 선택해주세요.")
    st.stop()

if not KEYWORD:
    st.info("👆 검색어를 입력하고 미디어 2개를 선택해주세요.")
    st.stop()

if M1 == M2:
    st.warning("⚠️ 서로 다른 미디어 2개를 선택해주세요.")
    st.stop()


# ─────────────────────────────────────────
# 데이터 수집
# ─────────────────────────────────────────

# 검색 기록 저장
history_entry = {"keyword": KEYWORD, "m1": M1, "m2": M2}
if history_entry not in st.session_state.history:
    st.session_state.history.append(history_entry)

with st.spinner(f"📡 {M1} 기사를 가져오는 중입니다..."):
    df1_raw = fetch_articles(KEYWORD, M1)

with st.spinner(f"📡 {M2} 기사를 가져오는 중입니다..."):
    df2_raw = fetch_articles(KEYWORD, M2)

# 날짜 필터 적용
df1 = apply_date_filter(df1_raw, date_filter_days)
df2 = apply_date_filter(df2_raw, date_filter_days)

# 기사 수 경고
if df1.empty:
    st.warning(f"'{KEYWORD}'에 대한 {M1} 기사를 찾을 수 없습니다. 다른 검색어를 시도해보세요.")
if df2.empty:
    st.warning(f"'{KEYWORD}'에 대한 {M2} 기사를 찾을 수 없습니다. 다른 검색어를 시도해보세요.")

if df1.empty and df2.empty:
    st.stop()

# 최소 기사 수 경고
if len(df1) < min_articles:
    st.info(f"ℹ️ {M1}의 수집 기사 수({len(df1)}개)가 최소 기사 수({min_articles}개)보다 적습니다.")
if len(df2) < min_articles:
    st.info(f"ℹ️ {M2}의 수집 기사 수({len(df2)}개)가 최소 기사 수({min_articles}개)보다 적습니다.")

# 불용어 및 단어 빈도
sw = get_stopwords(KEYWORD, media_names=[M1, M2])

texts1 = (df1["title"] + " " + df1["desc"]).tolist() if not df1.empty else []
texts2 = (df2["title"] + " " + df2["desc"]).tolist() if not df2.empty else []

freq1 = extract_word_freq(texts1, sw)
freq2 = extract_word_freq(texts2, sw)

# 감성 수치 계산
def sentiment_stats(df):
    if df.empty:
        return {"Positive": 0, "Negative": 0, "Neutral": 0}, 0.0, "Neutral"
    counts = df["sentiment"].value_counts().to_dict()
    for k in ["Positive", "Negative", "Neutral"]:
        counts.setdefault(k, 0)
    avg_pol = round(df["polarity"].mean(), 3)
    dominant = df["sentiment"].mode()[0] if not df.empty else "Neutral"
    return counts, avg_pol, dominant

counts1, avg_pol1, dominant1 = sentiment_stats(df1)
counts2, avg_pol2, dominant2 = sentiment_stats(df2)


# ─────────────────────────────────────────
# 상단 메트릭 카드
# ─────────────────────────────────────────

st.markdown(f"### 🔍 '{KEYWORD}' 분석 결과 — {M1} vs {M2}")
mc1, mc2, mc3, mc4, mc5 = st.columns(5)

mc1.metric(f"📄 {M1} 기사 수", f"{len(df1)}개")
mc2.metric(f"📄 {M2} 기사 수", f"{len(df2)}개")
mc3.metric(f"😊 {M1} 감성", sentiment_badge(dominant1), delta=f"평균 {avg_pol1}")
mc4.metric(f"😊 {M2} 감성", sentiment_badge(dominant2), delta=f"평균 {avg_pol2}")
mc5.metric("📊 감성 점수 차이", f"{abs(round(avg_pol1 - avg_pol2, 3))}")

st.divider()


# ─────────────────────────────────────────
# 탭 구성
# ─────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "☁️ 워드클라우드",
    "🔤 차별화 단어",
    "😊 감성 비교",
    "📰 헤드라인",
    "📊 요약 리포트",
    "📅 뉴스 언급 추이",
])


# ══════════════════════════════════════════
# 탭1: 워드클라우드
# ══════════════════════════════════════════
with tab1:
    wc_col1, wc_col2 = st.columns(2)

    with wc_col1:
        st.markdown(f"#### ☁️ {M1} 워드클라우드")
        fig_wc1 = make_wordcloud(freq1, "Blues")
        st.pyplot(fig_wc1)
        plt.close(fig_wc1)

    with wc_col2:
        st.markdown(f"#### ☁️ {M2} 워드클라우드")
        fig_wc2 = make_wordcloud(freq2, "Oranges")
        st.pyplot(fig_wc2)
        plt.close(fig_wc2)

    st.caption("두 미디어에서 수집한 기사 제목과 요약에서 가장 자주 등장한 단어를 시각화합니다.")

    # 상위 15개 단어 비교 그룹 바 차트
    st.markdown("#### 📊 상위 15개 단어 비교")

    top15_1 = dict(freq1.most_common(15))
    top15_2 = dict(freq2.most_common(15))
    all_words = list(dict.fromkeys(list(top15_1.keys()) + list(top15_2.keys())))

    bar_df = pd.DataFrame({
        "단어": all_words * 2,
        "빈도": [top15_1.get(w, 0) for w in all_words] + [top15_2.get(w, 0) for w in all_words],
        "미디어": [M1] * len(all_words) + [M2] * len(all_words),
    })

    fig_bar = px.bar(
        bar_df, x="단어", y="빈도", color="미디어",
        barmode="group",
        color_discrete_sequence=["#2196F3", "#FF9800"],
        title=f"상위 단어 빈도 비교: {M1} vs {M2}",
        labels={"단어": "단어", "빈도": "빈도", "미디어": "미디어"},
    )
    fig_bar.update_layout(xaxis_tickangle=-40, height=400)
    st.plotly_chart(fig_bar, use_container_width=True)
    st.caption("두 미디어의 상위 15개 단어를 빈도 기준으로 나란히 비교합니다. 높은 막대일수록 해당 미디어에서 자주 사용된 단어입니다.")


# ══════════════════════════════════════════
# 탭2: 차별화 단어
# ══════════════════════════════════════════
with tab2:
    st.markdown("#### 🔤 단어 차별화 분석")

    words1_set = set(freq1.keys())
    words2_set = set(freq2.keys())

    unique1 = {w: freq1[w] for w in words1_set - words2_set}
    unique2 = {w: freq2[w] for w in words2_set - words1_set}
    common  = {w: freq1[w] + freq2[w] for w in words1_set & words2_set}

    top_unique1 = sorted(unique1, key=lambda x: -unique1[x])[:10]
    top_unique2 = sorted(unique2, key=lambda x: -unique2[x])[:10]
    top_common  = sorted(common,  key=lambda x: -common[x])[:10]

    uc1, uc2, uc3 = st.columns(3)

    with uc1:
        st.markdown(f"**{M1} 고유 단어 Top 10**")
        if top_unique1:
            u1_df = pd.DataFrame({"단어": top_unique1, "빈도": [unique1[w] for w in top_unique1]})
            fig_u1 = px.bar(u1_df, x="빈도", y="단어", orientation="h",
                            color_discrete_sequence=["#2196F3"],
                            labels={"빈도": "빈도", "단어": "단어"})
            fig_u1.update_layout(yaxis=dict(autorange="reversed"), height=320, margin=dict(l=0))
            st.plotly_chart(fig_u1, use_container_width=True)
        else:
            st.info("고유 단어 없음")

    with uc2:
        st.markdown("**공통 단어 Top 10**")
        if top_common:
            c_df = pd.DataFrame({"단어": top_common, "빈도": [common[w] for w in top_common]})
            fig_c = px.bar(c_df, x="빈도", y="단어", orientation="h",
                           color_discrete_sequence=["#9b59b6"],
                           labels={"빈도": "빈도", "단어": "단어"})
            fig_c.update_layout(yaxis=dict(autorange="reversed"), height=320, margin=dict(l=0))
            st.plotly_chart(fig_c, use_container_width=True)
        else:
            st.info("공통 단어 없음")

    with uc3:
        st.markdown(f"**{M2} 고유 단어 Top 10**")
        if top_unique2:
            u2_df = pd.DataFrame({"단어": top_unique2, "빈도": [unique2[w] for w in top_unique2]})
            fig_u2 = px.bar(u2_df, x="빈도", y="단어", orientation="h",
                            color_discrete_sequence=["#FF9800"],
                            labels={"빈도": "빈도", "단어": "단어"})
            fig_u2.update_layout(yaxis=dict(autorange="reversed"), height=320, margin=dict(l=0))
            st.plotly_chart(fig_u2, use_container_width=True)
        else:
            st.info("고유 단어 없음")

    st.caption("왼쪽·오른쪽은 각 미디어에서만 나타나는 고유 단어, 가운데는 두 미디어 모두에서 등장하는 공통 단어입니다.")

    # 자동 인사이트 문구
    if top_unique1 and top_unique2:
        w1a = top_unique1[0] if len(top_unique1) > 0 else ""
        w1b = top_unique1[1] if len(top_unique1) > 1 else ""
        w2a = top_unique2[0] if len(top_unique2) > 0 else ""
        w2b = top_unique2[1] if len(top_unique2) > 1 else ""
        st.info(
            f"💡 **인사이트**: {M1}는 '{w1a}', '{w1b}' 같은 단어를 주로 사용하는 반면, "
            f"{M2}는 '{w2a}', '{w2b}'에 더 집중하는 경향이 있습니다."
        )


# ══════════════════════════════════════════
# 탭3: 감성 비교
# ══════════════════════════════════════════
with tab3:
    st.markdown("#### 😊 감성 분포 분석")

    sc1, sc2 = st.columns(2)

    def make_donut(counts, media_name):
        labels = ["긍정", "부정", "중립"]
        values = [counts.get("Positive", 0), counts.get("Negative", 0), counts.get("Neutral", 0)]
        colors = ["#2ecc71", "#e74c3c", "#95a5a6"]
        fig = go.Figure(data=[go.Pie(
            labels=labels, values=values,
            hole=0.5,
            marker=dict(colors=colors),
            textinfo="percent+label",
        )])
        fig.update_layout(
            title=f"{media_name} 감성 분포",
            height=300,
            showlegend=True,
            legend=dict(orientation="h"),
            margin=dict(t=40, b=0),
        )
        return fig

    with sc1:
        st.plotly_chart(make_donut(counts1, M1), use_container_width=True)
    with sc2:
        st.plotly_chart(make_donut(counts2, M2), use_container_width=True)

    st.caption("도넛 차트는 각 미디어 기사의 감성 비율을 나타냅니다. 초록=긍정, 빨강=부정, 회색=중립.")

    # 감성 비율 그룹 바 차트
    st.markdown(f"#### 📊 감성 분포 비교: {M1} vs {M2}")
    total1 = max(len(df1), 1)
    total2 = max(len(df2), 1)
    ratio_data = []
    for sent_en, sent_ko in SENTIMENT_KO.items():
        ratio_data.append({"감성": sent_ko, "비율 (%)": round(counts1.get(sent_en, 0) / total1 * 100, 1), "미디어": M1})
        ratio_data.append({"감성": sent_ko, "비율 (%)": round(counts2.get(sent_en, 0) / total2 * 100, 1), "미디어": M2})

    ratio_df = pd.DataFrame(ratio_data)
    fig_ratio = px.bar(
        ratio_df, x="감성", y="비율 (%)", color="미디어",
        barmode="group",
        color_discrete_sequence=["#2196F3", "#FF9800"],
        title=f"감성 분포 비교: {M1} vs {M2}",
        labels={"감성": "감성", "비율 (%)": "비율 (%)", "미디어": "미디어"},
    )
    st.plotly_chart(fig_ratio, use_container_width=True)
    st.caption("두 미디어의 긍정·부정·중립 기사 비율을 나란히 비교합니다.")

    # 날짜별 감성 추이 라인 차트
    st.markdown("#### 📈 날짜별 감성 점수 변화")

    def daily_sentiment(df, media):
        if df.empty:
            return pd.DataFrame()
        g = df.groupby("date")["polarity"].mean().reset_index()
        g.columns = ["날짜", "평균 감성 점수"]
        g["미디어"] = media
        return g

    trend1 = daily_sentiment(df1, M1)
    trend2 = daily_sentiment(df2, M2)
    trend_all = pd.concat([trend1, trend2], ignore_index=True)

    if not trend_all.empty:
        fig_trend = px.line(
            trend_all, x="날짜", y="평균 감성 점수", color="미디어",
            color_discrete_sequence=["#2196F3", "#FF9800"],
            markers=True,
            title="날짜별 감성 점수 변화",
            labels={"날짜": "날짜", "평균 감성 점수": "평균 감성 점수", "미디어": "미디어"},
        )
        # 중립선 점선
        fig_trend.add_hline(y=0, line_dash="dot", line_color="gray",
                            annotation_text="중립 기준선", annotation_position="right")
        st.plotly_chart(fig_trend, use_container_width=True)
        st.caption("날짜별 평균 감성 점수 변화를 보여줍니다. 0 기준선 위는 긍정, 아래는 부정입니다.")

    # 가장 긍정적 / 부정적 기사 Top 3
    st.markdown("#### 🌟 가장 긍정적인 기사 Top 3")
    pos_col1, pos_col2 = st.columns(2)

    def show_top_articles(df, col, sort_asc, label, media_name):
        with col:
            st.markdown(f"**{media_name}**")
            if df.empty:
                st.info("데이터 없음")
                return
            sorted_df = df.sort_values("polarity", ascending=sort_asc).head(3)
            display = sorted_df[["title", "source", "date", "sentiment", "polarity"]].copy()
            display["sentiment"] = display["sentiment"].map(SENTIMENT_KO)
            display.columns = ["제목", "출처", "날짜", "감성", "점수"]
            st.dataframe(display, use_container_width=True, hide_index=True)

    show_top_articles(df1, pos_col1, False, "가장 긍정적 기사 Top 3", M1)
    show_top_articles(df2, pos_col2, False, "가장 긍정적 기사 Top 3", M2)

    st.markdown("#### ⚡ 가장 부정적인 기사 Top 3")
    neg_col1, neg_col2 = st.columns(2)
    show_top_articles(df1, neg_col1, True, "가장 부정적 기사 Top 3", M1)
    show_top_articles(df2, neg_col2, True, "가장 부정적 기사 Top 3", M2)


# ══════════════════════════════════════════
# 탭4: 헤드라인 비교
# ══════════════════════════════════════════
with tab4:
    st.markdown("#### 📰 헤드라인 비교")

    filter_label = st.selectbox("감성 필터", ["전체", "긍정", "부정", "중립"])
    filter_val = FILTER_MAP[filter_label]

    def filter_df(df, fval):
        if df.empty:
            return df
        if fval is None:
            return df.sort_values("date", ascending=False).head(20)
        return df[df["sentiment"] == fval].sort_values("date", ascending=False).head(20)

    fd1 = filter_df(df1, filter_val)
    fd2 = filter_df(df2, filter_val)

    hcol1, hcol2 = st.columns(2)

    def render_headlines(df, col, media_name):
        with col:
            st.markdown(f"**{media_name}** ({len(df)}개)")
            if df.empty:
                st.info("해당 조건의 기사가 없습니다.")
                return
            for _, row in df.iterrows():
                date_str = row["date"].strftime("%Y년 %m월 %d일") if isinstance(row["date"], datetime.date) else str(row["date"])
                emoji = SENTIMENT_EMOJI.get(row["sentiment"], "")
                ko_sent = SENTIMENT_KO.get(row["sentiment"], row["sentiment"])
                st.markdown(f"""
<div class="article-card">
  <div class="article-title">{row['title']}</div>
  <div class="article-meta">📅 {date_str} &nbsp;|&nbsp; {emoji} {ko_sent} &nbsp;|&nbsp; 출처: {row['source']}</div>
  <div class="article-desc">{row['desc']}</div>
</div>
""", unsafe_allow_html=True)

    render_headlines(fd1, hcol1, M1)
    render_headlines(fd2, hcol2, M2)


# ══════════════════════════════════════════
# 탭5: 요약 리포트
# ══════════════════════════════════════════
with tab5:
    st.markdown("#### 📊 요약 리포트")

    today_str = datetime.date.today().strftime("%Y년 %m월 %d일")
    top1_word = freq1.most_common(1)[0][0] if freq1 else "N/A"
    top2_word = freq2.most_common(1)[0][0] if freq2 else "N/A"

    # 더 긍정적인 미디어 판단
    if avg_pol1 > avg_pol2:
        more_positive = M1
        tone = "더 긍정적"
    elif avg_pol2 > avg_pol1:
        more_positive = M2
        tone = "더 긍정적"
    else:
        more_positive = "두 미디어 모두"
        tone = "비슷하게"

    report_ko = f"""
**[분석 요약]**

🔍 검색어: **"{KEYWORD}"** | 분석 일시: {today_str}

📺 **{M1}**은(는) 총 **{len(df1)}개**의 기사를 수집했으며, 평균 감성 점수는 **{avg_pol1}** ({SENTIMENT_KO.get(dominant1, dominant1)})입니다.

📺 **{M2}**은(는) 총 **{len(df2)}개**의 기사를 수집했으며, 평균 감성 점수는 **{avg_pol2}** ({SENTIMENT_KO.get(dominant2, dominant2)})입니다.

🔤 **{M1}**이(가) 가장 많이 사용한 단어는 **'{top1_word}'**이며, **{M2}**은(는) **'{top2_word}'**를 특징적으로 사용했습니다.

📈 전반적으로 **{more_positive}**이(가) 이 주제를 {tone}으로 보도하는 경향이 있습니다.
"""
    st.markdown(report_ko)

    # 다운로드 버튼 (영어 텍스트)
    report_txt = generate_report_text(KEYWORD, M1, M2, df1, df2, freq1, freq2)
    st.download_button(
        label="📥 리포트 .txt로 다운로드",
        data=report_txt.encode("utf-8"),
        file_name=f"media_report_{KEYWORD}_{datetime.date.today()}.txt",
        mime="text/plain",
    )

    # 비교 테이블
    st.markdown("#### 📋 미디어별 비교 테이블")

    def pct(counts, key, total):
        return f"{round(counts.get(key, 0) / max(total, 1) * 100, 1)}%"

    top3_1 = ", ".join([w for w, _ in freq1.most_common(3)])
    top3_2 = ", ".join([w for w, _ in freq2.most_common(3)])

    compare_df = pd.DataFrame({
        "항목": ["수집 기사 수", "평균 감성 점수", "긍정 비율", "부정 비율", "주요 단어 1~3위"],
        M1: [
            f"{len(df1)}개",
            avg_pol1,
            pct(counts1, "Positive", len(df1)),
            pct(counts1, "Negative", len(df1)),
            top3_1,
        ],
        M2: [
            f"{len(df2)}개",
            avg_pol2,
            pct(counts2, "Positive", len(df2)),
            pct(counts2, "Negative", len(df2)),
            top3_2,
        ],
    })
    st.dataframe(compare_df, use_container_width=True, hide_index=True)
    st.caption("두 미디어의 주요 수치를 한눈에 비교합니다.")




# ══════════════════════════════════════════
# 탭6: 장기 뉴스 언급 빈도 트렌드
# ══════════════════════════════════════════
with tab6:
    st.markdown("#### 📅 장기 뉴스 언급 빈도 트렌드")
    st.markdown(
        f"**'{KEYWORD}'** 키워드가 최근 **10년 / 20년 / 30년** 동안 뉴스에서 "
        f"얼마나 자주 언급됐는지 연도별 기사 수로 추이를 확인합니다."
    )

    # ── 기간 선택 ──────────────────────────────────────────────
    period_label = st.radio(
        "📆 분석 기간 선택",
        options=["10년", "20년", "30년"],
        index=0,
        horizontal=True,
    )
    PERIOD_YEARS = {"10년": 10, "20년": 20, "30년": 30}
    years_back = PERIOD_YEARS[period_label]
    current_year = datetime.date.today().year
    start_year = current_year - years_back

    # ── Google News RSS 연도별 수집 함수 ───────────────────────
    @st.cache_data(ttl=3600)
    def fetch_yearly_mention_count(kw: str, year: int) -> int:
        """
        Google News RSS에서 특정 연도의 키워드 언급 기사 수를 반환.
        after:YYYY-01-01 before:YYYY-12-31 필터 사용.
        네트워크 불가 시 0 반환.
        """
        encoded = quote(f"{kw} after:{year}-01-01 before:{year}-12-31")
        url = (
            f"https://news.google.com/rss/search"
            f"?q={encoded}&hl=en&gl=US&ceid=US:en"
        )
        try:
            resp = requests.get(
                url, timeout=12,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            )
            resp.raise_for_status()
            soup = BeautifulSoup(resp.content, "lxml-xml")
            items = soup.find_all("item")
            return len(items)
        except Exception:
            return 0

    # ── 연도 범위 생성 및 수집 ─────────────────────────────────
    year_range = list(range(start_year, current_year + 1))

    # 수집 진행률 표시
    progress_bar = st.progress(0, text="연도별 기사 수집을 시작합니다...")
    counts_by_year = {}

    for i, yr in enumerate(year_range):
        progress_bar.progress(
            (i + 1) / len(year_range),
            text=f"📡 {yr}년 기사 수집 중... ({i+1}/{len(year_range)})"
        )
        counts_by_year[yr] = fetch_yearly_mention_count(KEYWORD, yr)

    progress_bar.empty()

    # ── DataFrame 생성 ─────────────────────────────────────────
    mention_df = pd.DataFrame({
        "연도":   list(counts_by_year.keys()),
        "기사 수": list(counts_by_year.values()),
    })

    total_articles = mention_df["기사 수"].sum()

    if total_articles == 0:
        st.warning(
            f"⚠️ '{KEYWORD}'에 대한 장기 기사 데이터를 가져오지 못했습니다. "
            "네트워크 상태를 확인하거나 잠시 후 다시 시도해주세요."
        )
        st.stop()

    # ── 요약 메트릭 ────────────────────────────────────────────
    peak_row_m  = mention_df.loc[mention_df["기사 수"].idxmax()]
    peak_yr     = int(peak_row_m["연도"])
    peak_cnt    = int(peak_row_m["기사 수"])
    avg_cnt     = round(mention_df["기사 수"].mean(), 1)
    first_cnt   = int(mention_df["기사 수"].iloc[0])
    last_cnt    = int(mention_df["기사 수"].iloc[-1])
    change_pct  = round((last_cnt - first_cnt) / max(first_cnt, 1) * 100, 1)

    mm1, mm2, mm3, mm4 = st.columns(4)
    mm1.metric("📰 총 수집 기사",   f"{total_articles:,}개")
    mm2.metric("📈 가장 많이 언급된 해", f"{peak_yr}년", f"{peak_cnt}건")
    mm3.metric("📊 연평균 기사 수", f"{avg_cnt}건")
    mm4.metric(
        "📉 기간 내 변화율",
        f"{'+' if change_pct >= 0 else ''}{change_pct}%",
        f"{start_year}년 → {current_year}년"
    )

    st.divider()

    # ── 메인 Area 차트 (연도별 기사 수) ───────────────────────
    # 5년 이동 평균 추가
    mention_df = mention_df.sort_values("연도").reset_index(drop=True)
    mention_df["이동평균"] = (
        mention_df["기사 수"]
        .rolling(window=min(3, len(mention_df)), min_periods=1)
        .mean()
        .round(1)
    )

    fig_main = go.Figure()

    # 실제 기사 수 (막대)
    fig_main.add_trace(go.Bar(
        x=mention_df["연도"],
        y=mention_df["기사 수"],
        name="연간 기사 수",
        marker_color=[
            "#e74c3c" if yr == peak_yr else "#3498db"
            for yr in mention_df["연도"]
        ],
        opacity=0.8,
        hovertemplate="<b>%{x}년</b><br>기사 수: %{y}건<extra></extra>",
    ))

    # 이동 평균 라인
    fig_main.add_trace(go.Scatter(
        x=mention_df["연도"],
        y=mention_df["이동평균"],
        mode="lines+markers",
        name="이동 평균 (3년)",
        line=dict(color="#e67e22", width=2.5, dash="dot"),
        marker=dict(size=5),
        hovertemplate="<b>%{x}년</b><br>이동평균: %{y:.1f}건<extra></extra>",
    ))

    # 최고점 별표 마커
    fig_main.add_trace(go.Scatter(
        x=[peak_yr],
        y=[peak_cnt],
        mode="markers+text",
        name=f"최다 언급 ({peak_yr}년)",
        marker=dict(size=16, color="#e74c3c", symbol="star"),
        text=[f"최고 {peak_cnt}건"],
        textposition="top center",
        hoverinfo="skip",
    ))

    fig_main.update_layout(
        title=f"'{KEYWORD}' 뉴스 언급 빈도 추이 — 최근 {period_label} ({start_year}~{current_year})",
        xaxis=dict(title="연도", dtick=1 if years_back <= 15 else 2, tickangle=-45),
        yaxis=dict(title="기사 수 (건)"),
        height=440,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        bargap=0.25,
    )
    st.plotly_chart(fig_main, use_container_width=True)
    st.caption(
        "막대: 해당 연도 Google News RSS에서 수집된 기사 수 | "
        "점선: 3년 이동 평균 | 빨간 막대: 가장 많이 언급된 해. "
        "Google News RSS는 최신 기사 중심으로 수집되므로 오래된 연도일수록 수치가 낮을 수 있습니다."
    )

    # ── 구간별 합계 비교 ───────────────────────────────────────
    st.markdown(f"#### 📊 구간별 총 언급 기사 수 비교")

    # 연도를 5년 단위로 묶기
    bin_size = 5
    mention_df["구간"] = (
        (mention_df["연도"] // bin_size) * bin_size
    ).apply(lambda y: f"{y}~{y+bin_size-1}년")

    era_df = mention_df.groupby("구간", sort=False)["기사 수"].sum().reset_index()
    era_df.columns = ["기간", "총 기사 수"]

    fig_era = px.bar(
        era_df,
        x="기간",
        y="총 기사 수",
        title=f"5년 구간별 총 언급 기사 수: '{KEYWORD}'",
        labels={"기간": "기간", "총 기사 수": "총 기사 수 (건)"},
        color="총 기사 수",
        color_continuous_scale=["#aed6f1", "#1a5276"],
        text="총 기사 수",
    )
    fig_era.update_traces(texttemplate="%{text}건", textposition="outside")
    fig_era.update_layout(height=360, coloraxis_showscale=False, xaxis_tickangle=-30)
    st.plotly_chart(fig_era, use_container_width=True)
    st.caption("5년 단위로 묶어 시대별 총 언급량을 비교합니다. 어느 시기에 이 키워드가 가장 활발히 보도됐는지 한눈에 파악할 수 있습니다.")

    # ── 연도별 데이터 테이블 ───────────────────────────────────
    with st.expander("📋 연도별 상세 데이터 보기"):
        display_mention = mention_df[["연도", "기사 수", "이동평균"]].copy()
        display_mention.columns = ["연도", "기사 수 (건)", "3년 이동평균"]
        display_mention = display_mention.sort_values("연도", ascending=False).reset_index(drop=True)
        st.dataframe(display_mention, use_container_width=True, hide_index=True)

    # ── 자동 인사이트 ─────────────────────────────────────────
    trend_dir = "증가" if change_pct > 5 else ("감소" if change_pct < -5 else "비슷하게 유지")
    st.info(
        f"💡 **인사이트**: '{KEYWORD}'의 뉴스 언급 빈도는 {start_year}년부터 {current_year}년까지 "
        f"전반적으로 **{trend_dir}** 추세입니다. "
        f"가장 많이 언급된 해는 **{peak_yr}년** ({peak_cnt}건)이며, "
        f"{years_back}년간 연평균 **{avg_cnt}건**의 기사가 수집됐습니다."
    )
