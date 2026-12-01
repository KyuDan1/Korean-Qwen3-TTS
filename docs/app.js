'use strict';
const tracks = JSON.parse(document.getElementById('track-data').textContent);
const audio = document.getElementById('audio-player');
const player = document.getElementById('player');
const error = document.getElementById('player-error');
let currentId = null;
let playRequest = 0;
function syncPlayback() {
  document.querySelectorAll('[data-play]').forEach(button => {
    const active = button.dataset.play === currentId && !audio.paused && !audio.ended;
    button.setAttribute('aria-pressed', String(active));
    const track = tracks[button.dataset.play];
    button.setAttribute('aria-label', `${track.name} ${active ? '일시정지' : '재생'}`);
    button.querySelector('path').setAttribute('d', active ? 'M5 4h3v12H5ZM12 4h3v12h-3Z' : 'M6 3.8 16 10 6 16.2Z');
    button.closest('[data-voice]')?.classList.toggle('is-playing', active);
  });
}
function showError() {
  error.textContent = '음성을 불러오지 못했습니다. WAV 다운로드 링크로 다시 시도해 주세요.';
  error.hidden = false;
}
document.querySelectorAll('[data-play]').forEach(button => button.addEventListener('click', async () => {
  const request = ++playRequest;
  const id = button.dataset.play;
  if (currentId === id && !audio.paused) { audio.pause(); return; }
  error.hidden = true;
  const track = tracks[id];
  if (currentId !== id) {
    audio.pause();
    currentId = id;
    audio.src = track.audio;
  }
  document.getElementById('player-name').textContent = track.name;
  document.getElementById('player-text').textContent = track.text;
  const download = document.getElementById('player-download');
  download.href = track.audio;
  download.download = `${track.speaker}.wav`;
  player.hidden = false;
  try { await audio.play(); }
  catch (exception) { if (request === playRequest && exception.name !== 'AbortError') showError(); }
  syncPlayback();
}));
['play','pause','ended'].forEach(event => audio.addEventListener(event, syncPlayback));
audio.addEventListener('error', showError);
document.getElementById('close-player').addEventListener('click', () => {
  playRequest++;
  audio.pause();
  player.hidden = true;
  const previous = currentId;
  currentId = null;
  syncPlayback();
  document.querySelector(`[data-play="${previous}"]`)?.focus();
});
let category = '전체';
const search = document.getElementById('voice-search');
function filterVoices() {
  const query = search.value.trim().toLocaleLowerCase();
  let count = 0;
  document.querySelectorAll('[data-voice]').forEach(card => {
    const visible = (category === '전체' || card.dataset.category === category) && card.dataset.search.toLocaleLowerCase().includes(query);
    card.hidden = !visible;
    if (visible) count++;
  });
  document.getElementById('result-count').textContent = `${count}개의 목소리`;
  document.getElementById('empty-state').hidden = count !== 0;
}
search.addEventListener('input', filterVoices);
document.querySelectorAll('[data-filter]').forEach(button => button.addEventListener('click', () => {
  category = button.dataset.filter;
  document.querySelectorAll('[data-filter]').forEach(other => other.setAttribute('aria-pressed', String(other === button)));
  filterVoices();
}));
document.querySelectorAll('[data-number-tab]').forEach(button => button.addEventListener('click', () => {
  document.querySelectorAll('[data-number-tab]').forEach(other => other.setAttribute('aria-pressed', String(other === button)));
  document.querySelectorAll('[data-number-speaker]').forEach(card => { card.hidden = card.dataset.numberSpeaker !== button.dataset.numberTab; });
}));
document.getElementById('copy-code').addEventListener('click', async () => {
  const status = document.getElementById('copy-status');
  try { await navigator.clipboard.writeText(document.getElementById('quickstart').textContent); status.textContent = '명령어를 복사했습니다.'; }
  catch { status.textContent = '자동 복사를 사용할 수 없습니다. 명령어를 선택해 복사해 주세요.'; }
});
