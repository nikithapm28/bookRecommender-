const select = document.getElementById('userSelect');
const loadButton = document.getElementById('loadButton');
const collabList = document.getElementById('collaborativeList');
const contentList = document.getElementById('contentList');
const hybridList = document.getElementById('hybridList');
const collabStatus = document.getElementById('collabStatus');
const contentStatus = document.getElementById('contentStatus');
const hybridStatus = document.getElementById('hybridStatus');

function renderList(listEl, items) {
  if (!items || items.length === 0) {
    listEl.innerHTML = '<li>No recommendations available.</li>';
    return;
  }

  listEl.innerHTML = items.map((item) => {
    return `<li>${item.title}<span class="score">${item.score}</span></li>`;
  }).join('');
}

function renderStatus(node, status) {
  if (status === 'cold-start') {
    node.textContent = 'Cold-start reader';
    return;
  }
  if (status === 'limited-history') {
    node.textContent = 'Limited reading history';
    return;
  }
  node.textContent = 'Stable profile';
}

async function loadRecommendations() {
  const userId = select.value;
  const response = await fetch(`/api/recommendations?user_id=${userId}`);
  const data = await response.json();

  renderStatus(collabStatus, data.cold_start_status);
  renderStatus(contentStatus, data.cold_start_status);
  renderStatus(hybridStatus, data.cold_start_status);

  renderList(collabList, data.collaborative);
  renderList(contentList, data.content_based);
  renderList(hybridList, data.hybrid);
}

loadButton.addEventListener('click', loadRecommendations);
loadRecommendations();
