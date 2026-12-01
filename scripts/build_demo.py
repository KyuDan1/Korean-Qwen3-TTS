"""Build the dependency-free GitHub Pages listening gallery from local sample metadata."""
import array
import hashlib
import html
import json
from pathlib import Path
import wave

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
GH = 'https://github.com/KyuDan1/Korean-Qwen3-TTS'
HF = 'https://huggingface.co/collections/Kyudan/korean-qwen3-tts-6b0ed35b5a8a8adb03f92e0a'
e = html.escape


def waveform(path, count=48):
    with wave.open(str(path)) as f:
        assert f.getsampwidth() == 2 and f.getframerate() == 24000
        duration = f.getnframes() / f.getframerate()
        audio = array.array('h', f.readframes(f.getnframes()))
    stride = max(1, len(audio) // count)
    peaks = [max((abs(x) for x in audio[i*stride:(i+1)*stride]), default=0) for i in range(count)]
    scale = max(peaks) or 1
    bars = ''.join(f'<rect x="{i*6}" y="{(64-max(4,p/scale*56))/2:.1f}" width="3" height="{max(4,p/scale*56):.1f}" rx="1.5"/>' for i,p in enumerate(peaks))
    return duration, f'<svg class="waveform" viewBox="0 0 {count*6} 64" aria-hidden="true">{bars}</svg>'


def play(item, label='듣기', large=False):
    return f'<button class="play-button{" play-large" if large else ""}" type="button" data-play="{e(item["id"],quote=True)}" aria-label="{e(item["name"])} {e(label)}" aria-pressed="false"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6 3.8 16 10 6 16.2Z"/></svg><span>{label}</span></button>'


def main():
    voices = json.loads((DOCS/'voices.json').read_text())
    numbers = json.loads((DOCS/'numbers.json').read_text())
    tracks = {}
    samples = []
    cards = []
    for v in voices:
        v['id'] = 'voice-'+v['speaker']
        duration, svg = waveform(DOCS/v['audio'])
        v['duration'] = round(duration,2)
        tracks[v['id']] = {k:v[k] for k in ('id','name','audio','text','speaker')}
        samples.append({'id':v['id'],'audio':v['audio'],'speaker':v['speaker'],'text':v['text'],'duration':v['duration'],'sample_rate':24000,'sha256':hashlib.sha256((DOCS/v['audio']).read_bytes()).hexdigest(),'provenance':v.get('provenance','Generated from released checkpoint')})
        cards.append(f'''<article class="voice-card" id="voice-{e(v['speaker'])}" data-voice data-category="{e(v['category'])}" data-search="{e(v['name']+' '+v['speaker']+' '+v['description'],quote=True)}">
        <div class="voice-heading"><div class="voice-initial" aria-hidden="true">{e(v['name'][0])}</div><div><h3>{e(v['name'])}</h3><span class="voice-id">{e(v['speaker'])}</span></div><span class="tag">{e(v['category'])}</span></div>
        <p class="voice-description">{e(v['description'])}</p><p class="sample-text">“{e(v['text'])}”</p>
        <div class="wave-row">{svg}<span>{duration:.1f}초</span></div>
        <div class="card-actions">{play(v)}<a href="{e(v['audio'])}" download="{e(v['speaker'])}.wav" aria-label="{e(v['name'])} WAV 다운로드">WAV</a><a href="https://huggingface.co/{e(v['model'])}">모델</a></div></article>''')
    number_cards=[]
    for n in numbers:
        n['name']='민준' if n['speaker']=='minjoon' else '민지'
        n['id']='number-'+n['id']
        duration,svg=waveform(DOCS/n['audio'])
        tracks[n['id']]={k:n[k] for k in ('id','name','audio','text','speaker')}
        samples.append({'id':n['id'],'audio':n['audio'],'speaker':n['speaker'],'text':n['text'],'duration':round(duration,2),'sample_rate':24000,'sha256':hashlib.sha256((DOCS/n['audio']).read_bytes()).hexdigest(),'provenance':n.get('provenance','Generated from released Minji checkpoint via the local Qwen inference runtime; original numeric text supplied unchanged')})
        text=e(n['text'])
        for mark in n['highlights']: text=text.replace(e(mark),f'<mark>{e(mark)}</mark>')
        number_cards.append(f'''<article class="number-card" data-number-speaker="{e(n['speaker'])}" {'hidden' if n['speaker']!='minjoon' else ''}>
        <span class="section-kicker">{e(n['title'])}</span><p>{text}</p><div class="number-bottom"><span>{n['name']} · {duration:.1f}초</span>{play(n,'예시 듣기')}</div></article>''')
    featured=voices[0]
    _,hero_wave=waveform(DOCS/featured['audio'],64)
    categories=['전체','내레이션','아나운서','아동','방언']
    chips=''.join(f'<button type="button" class="filter-chip" data-filter="{c}" aria-pressed="{str(i==0).lower()}">{c}<span>{len(voices) if i==0 else sum(v["category"]==c for v in voices)}</span></button>' for i,c in enumerate(categories))
    page=f'''<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="theme-color" content="#f7f9fc">
<title>Korean Qwen3-TTS — 16개의 한국어 목소리</title><meta name="description" content="민준부터 민지까지, 한국어 TTS 모델 16개의 목소리를 들어보세요. 날짜·금액·소수·퍼센트 음성 예시와 공개 모델, 추론·학습 코드를 제공합니다.">
<link rel="icon" href="favicon.svg" type="image/svg+xml"><link rel="stylesheet" href="styles.css"><script defer src="app.js"></script></head>
<body><a class="skip-link" href="#voices">목소리 목록으로 건너뛰기</a>
<header class="header shell"><a class="brand" href="#top" aria-label="Korean Qwen3-TTS 홈"><img class="brand-icon" src="favicon.svg" width="27" height="27" alt="">Korean Qwen3-TTS</a><nav aria-label="주요 메뉴"><a href="#voices">목소리</a><a href="#numbers">숫자와 단위</a><a href="{GH}">GitHub</a></nav></header>
<main id="top"><section class="hero shell"><div class="hero-copy"><div class="eyebrow"><span>OPEN WEIGHTS</span> 한국어 음성 모델 컬렉션</div><h1>한국어의 디테일을,<br><em>목소리로.</em></h1><p class="hero-description">숫자와 단위부터 서로 다른 말투까지.<br> Qwen3-TTS로 학습한 16개의 한국어 목소리를 직접 들어보세요.</p><div class="hero-actions"><a class="primary-link" href="#voices">목소리 들어보기</a><a class="secondary-link" href="{HF}">모델 다운로드</a></div><div class="hero-facts"><span><strong>16</strong> 공개 목소리</span><span><strong>24 kHz</strong> WAV 오디오</span><span><strong>1.7B</strong> Qwen3-TTS</span></div></div>
<div class="featured"><div class="featured-heading"><span class="section-kicker">FEATURED VOICE</span><span class="tag">내레이션</span></div><div class="featured-name"><h2>민준</h2><span>부드럽고 가까운 한국어 목소리</span></div><p>“{e(featured['text'])}”</p><div class="hero-wave">{hero_wave}</div><div class="featured-bottom">{play(featured,'민준 듣기',True)}<span>{featured['duration']:.1f}초 · 한국어</span></div></div></section>
<section class="highlights shell" aria-label="모델의 특징"><article><span class="feature-icon" aria-hidden="true">가</span><div><h2>한국어에 맞춘 목소리</h2><p>뉴스 낭독, 일상 대화, 지역 방언까지.<br>문장에 어울리는 말투를 골라보세요.</p></div></article><article><span class="feature-icon" aria-hidden="true">%</span><div><h2>숫자와 단위도 문장 속에서</h2><p>날짜·금액·소수·퍼센트 읽기.<br>원문과 생성된 음성을 함께 확인하세요.</p></div></article><article><span class="feature-icon code-icon" aria-hidden="true">&lt;/&gt;</span><div><h2>직접 실행하고, 더 학습하고</h2><p>모델 가중치와 추론·학습 코드 공개.<br>원하는 환경에서 시작할 수 있습니다.</p></div></article></section>
<section id="voices" class="voices-section shell"><div class="section-heading"><div><span class="section-kicker">VOICE LIBRARY</span><h2>어떤 목소리를 찾고 있나요?</h2><p>재생 버튼을 누르면 전체 샘플을 들을 수 있습니다.</p></div><label class="search-box"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4.5 4.5"/></svg><span class="sr-only">목소리 검색</span><input id="voice-search" type="search" placeholder="이름 또는 목소리 검색" autocomplete="off"></label></div><div class="filter-row"><div class="filter-chips" role="group" aria-label="목소리 종류">{chips}</div><span id="result-count" aria-live="polite">16개의 목소리</span></div><div class="voice-grid">{''.join(cards)}</div><p id="empty-state" hidden>검색 결과가 없습니다. 다른 이름이나 종류로 찾아보세요.</p></section>
<section id="numbers" class="numbers-section"><div class="shell"><div class="section-heading"><div><span class="section-kicker">NUMBERS, UNITS & KOREAN</span><h2>12만 4,500원도,<br>85%도 자연스럽게.</h2><p>날짜·금액·소수·퍼센트를 읽는 음성을 들어보세요.<br>민준의 기존 예시와 공개 민지 모델로 새로 생성한 예시를 비교해 보세요.</p></div><div class="number-tabs" role="group" aria-label="숫자 예시 화자 선택"><button type="button" data-number-tab="minjoon" aria-pressed="true">민준</button><button type="button" data-number-tab="minji" aria-pressed="false">민지</button></div></div><div class="number-grid">{''.join(number_cards)}</div><p class="sample-note">표시된 문장이 실제 입력 원문입니다. 민준 예시는 ‘85퍼센트’, 민지 예시는 ‘85%’를 입력했습니다. 생성 품질은 문장과 화자에 따라 달라질 수 있으며, 예시는 정량 성능 평가가 아닙니다.</p></div></section>
<section class="start-section shell"><div><span class="section-kicker">MAKE IT YOURS</span><h2>마음에 드는 목소리를<br>프로젝트에 담아보세요.</h2><p>Hugging Face에서 모델을 받고,<br>GitHub의 추론 예제로 바로 시작하세요.</p><div class="hero-actions"><a class="primary-link" href="{GH}#빠른-추론">사용법 보기</a><a class="secondary-link" href="{GH}/tree/main/finetuning">학습 코드</a></div></div><div class="code-panel"><div><span>터미널에서 시작하기</span><button type="button" id="copy-code">복사</button></div><pre id="quickstart">git clone https://github.com/KyuDan1/Korean-Qwen3-TTS.git
cd Korean-Qwen3-TTS
pip install -e .
python inference.py \\
  --model Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-minjoon \\
  --text "안녕하세요. 반갑습니다."</pre><p id="copy-status" aria-live="polite"></p></div></section></main>
<footer class="shell"><div class="footer-brand">Korean Qwen3-TTS<span>한국어의 다양한 목소리를 위한 공개 모델.</span></div><div><a href="{GH}">GitHub</a><a href="{HF}">Hugging Face</a><a href="{GH}/blob/main/docs/SAMPLES.md">샘플 정보</a></div><p>Qwen3-TTS 기반 · 학습 데이터: in-house dataset (소유자 설명) · 합성 음성 예시</p></footer>
<aside id="player" class="player" hidden aria-label="음성 재생"><div class="player-inner"><div class="now-playing"><span class="section-kicker">NOW PLAYING</span><strong id="player-name"></strong><span id="player-text"></span></div><audio id="audio-player" controls preload="none"></audio><a id="player-download" download>WAV 다운로드</a><button type="button" id="close-player" aria-label="재생 중지 및 플레이어 닫기">×</button></div><p id="player-error" role="alert" hidden></p></aside>
<noscript><div class="shell no-script">목소리의 WAV 링크로 음성을 들을 수 있습니다. 검색·필터·통합 플레이어는 JavaScript를 켜면 이용할 수 있습니다.</div></noscript>
<script id="track-data" type="application/json">{json.dumps(tracks,ensure_ascii=False).replace('<','\\u003c')}</script></body></html>'''
    (DOCS/'index.html').write_text(page,encoding='utf-8')
    (DOCS/'sample-manifest.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2)+'\n')
    print(f'Built {len(voices)} voices and {len(numbers)} numeric examples')


if __name__=='__main__':main()
