const readerForm = document.getElementById('reader-form');
const readerInput = document.getElementById('reader-id');
const recommendationList = document.getElementById('recommendation-list');
const message = document.getElementById('dashboard-message');
const tabs = [...document.querySelectorAll('.method-tab')];

let dashboard = null;
let selectedMethod = 'Popularity baseline';
let loading = false;

const number = (value, digits = 0) => {
  if (value === undefined || value === null || Number.isNaN(Number(value))) return '—';
  return Number(value).toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
};

function showMessage(text) {
  message.textContent = text;
  message.hidden = !text;
}

function renderRecommendations() {
  recommendationList.replaceChildren();
  const books = dashboard?.recommendations?.[selectedMethod] || [];
  if (!books.length) {
    const empty = document.createElement('li');
    empty.className = 'book-row';
    empty.textContent = 'No unseen book suggestions are available for this reader.';
    recommendationList.append(empty);
    return;
  }

  for (const [index, book] of books.entries()) {
    const item = document.createElement('li');
    item.className = 'book-row';

    const rank = document.createElement('span');
    rank.className = 'book-rank';
    rank.textContent = String(index + 1).padStart(2, '0');

    const info = document.createElement('span');
    info.className = 'book-info';
    const title = document.createElement('span');
    title.className = 'book-title';
    title.textContent = book.title;
    const author = document.createElement('span');
    author.className = 'book-author';
    author.textContent = `${book.author}${book.year ? ` · ${book.year}` : ''}`;
    info.append(title, author);

    const score = document.createElement('span');
    score.className = 'book-score';
    const value = document.createElement('strong');
    value.textContent = `${number(book.score, 2)} ★`;
    const label = document.createElement('small');
    label.textContent = selectedMethod === 'Popularity baseline'
      ? `${number(book.training_rating_count)} training ratings`
      : `${book.score_label} · ${number(book.training_rating_count)} ratings`;
    score.append(value, label);
    item.append(rank, info, score);
    recommendationList.append(item);
  }
}

function renderReader() {
  if (!dashboard?.reader) return;
  const reader = dashboard.reader;
  document.getElementById('reader-avatar').textContent = String(reader.id).slice(-2).padStart(2, '0');
  document.getElementById('reader-title').textContent = `Reader ${number(reader.id)}`;
  document.getElementById('reader-subtitle').textContent = `${number(reader.ratings)} books rated in the dataset`;
  document.getElementById('reader-average').textContent = number(reader.average_rating, 2);
}

function renderEvaluation() {
  if (!dashboard) return;
  const body = document.getElementById('model-table-body');
  body.replaceChildren();
  const rows = [
    ['Popularity baseline', null, dashboard.ranking_metrics?.['Popularity baseline']],
    ['Global mean baseline', dashboard.baseline_global_mean, null],
    ['Linear Regression', dashboard.rating_metrics?.['Linear Regression'], dashboard.ranking_metrics?.['Linear Regression']],
    ['Random Forest', dashboard.rating_metrics?.['Random Forest'], dashboard.ranking_metrics?.['Random Forest']],
  ];
  for (const [name, rating, ranking] of rows) {
    const row = document.createElement('tr');
    const values = [name, number(rating?.rmse, 3), number(rating?.mae, 3), number(ranking?.ndcg_at_10, 4), number(ranking?.catalog_coverage, 4)];
    for (const value of values) {
      const cell = document.createElement('td');
      cell.textContent = value;
      row.append(cell);
    }
    body.append(row);
  }
  const sample = dashboard.evaluation_sample || {};
  document.getElementById('evaluation-size').textContent = sample.users_evaluated
    ? `${number(sample.users_evaluated)} readers · top ${sample.k || 10}`
    : 'Fixed test split';

  const ranking = dashboard.ranking_metrics || {};
  const best = Object.entries(ranking).sort((a, b) => (b[1]?.ndcg_at_10 || 0) - (a[1]?.ndcg_at_10 || 0))[0];
  if (best) {
    document.getElementById('best-ndcg').textContent = number(best[1].ndcg_at_10, 3);
    document.getElementById('best-ndcg-method').textContent = best[0];
  }

  const baseline = dashboard.baseline_global_mean || {};
  const ratingRows = [
    ['Mean baseline', baseline],
    ['Linear Regression', dashboard.rating_metrics?.['Linear Regression']],
    ['Random Forest', dashboard.rating_metrics?.['Random Forest']],
  ].filter(([, metrics]) => metrics?.rmse !== undefined);
  const bars = document.getElementById('rating-model-bars');
  bars.replaceChildren();
  const maximum = Math.max(...ratingRows.map(([, metrics]) => metrics.rmse), 1);
  for (const [name, metrics] of ratingRows) {
    const row = document.createElement('div');
    row.className = 'metric-row';
    const label = document.createElement('span');
    label.className = 'metric-name';
    label.textContent = name;
    const track = document.createElement('span');
    track.className = 'metric-track';
    const fill = document.createElement('span');
    fill.className = 'metric-fill';
    fill.style.width = `${Math.max(4, metrics.rmse / maximum * 100)}%`;
    track.append(fill);
    const value = document.createElement('span');
    value.className = 'metric-value';
    value.textContent = number(metrics.rmse, 3);
    row.append(label, track, value);
    bars.append(row);
  }
}

async function loadDashboard(userId) {
  if (loading) return;
  loading = true;
  showMessage('Loading recommendations and model results…');
  try {
    const response = await fetch(`/api/dashboard?user_id=${encodeURIComponent(userId)}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'The dashboard could not load.');
    dashboard = data;
    renderReader();
    renderEvaluation();
    renderRecommendations();
    showMessage('');
  } catch (error) {
    showMessage(error.message);
  } finally {
    loading = false;
  }
}

readerForm.addEventListener('submit', (event) => {
  event.preventDefault();
  loadDashboard(readerInput.value);
});

for (const tab of tabs) {
  tab.addEventListener('click', () => {
    selectedMethod = tab.dataset.method;
    for (const item of tabs) {
      const active = item === tab;
      item.classList.toggle('is-active', active);
      item.setAttribute('aria-selected', String(active));
    }
    renderRecommendations();
  });
}

loadDashboard(readerInput.value);
