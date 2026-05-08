/**
 * static/js/dashboard.js
 * PCA 대시보드 보조 유틸리티 함수
 * (주요 로직은 dashboard.html 인라인 스크립트에 포함)
 */

/**
 * 숫자를 한국어 금액 형식으로 포맷
 * @param {number} value
 * @returns {string}
 */
function formatKRW(value) {
  if (value === null || value === undefined) return '—';
  return Number(value).toLocaleString('ko-KR') + '원';
}

/**
 * 숫자를 소수점 n자리로 반올림
 * @param {number} value
 * @param {number} decimals
 * @returns {string}
 */
function formatFixed(value, decimals = 2) {
  if (value === null || value === undefined) return '—';
  return Number(value).toFixed(decimals);
}

/**
 * 클러스터 번호 → 배지 HTML
 * @param {number} label
 * @returns {string}
 */
function clusterBadge(label) {
  const colors = { 0: 'primary', 1: 'success', 2: 'danger' };
  const names  = { 0: '프리미엄', 1: '일반', 2: '비활성' };
  const color  = colors[label] ?? 'secondary';
  const name   = names[label]  ?? `C${label}`;
  return `<span class="badge bg-${color}">${name}</span>`;
}

/**
 * API 에러 응답을 사용자 친화적 메시지로 변환
 * @param {Response} response
 * @returns {Promise<string>}
 */
async function parseErrorMessage(response) {
  try {
    const body = await response.json();
    return body.detail || body.message || `HTTP ${response.status}`;
  } catch {
    return `HTTP ${response.status} ${response.statusText}`;
  }
}

/**
 * 토스트 알림 표시
 * @param {string} message
 * @param {'success'|'danger'|'warning'|'info'} type
 */
function showToast(message, type = 'info') {
  const container = document.getElementById('toastContainer');
  if (!container) return;
  const id   = `toast_${Date.now()}`;
  const html = `
    <div id="${id}" class="toast align-items-center text-bg-${type} border-0 mb-2" role="alert">
      <div class="d-flex">
        <div class="toast-body">${message}</div>
        <button type="button" class="btn-close btn-close-white me-2 m-auto"
                data-bs-dismiss="toast"></button>
      </div>
    </div>`;
  container.insertAdjacentHTML('beforeend', html);
  const el = document.getElementById(id);
  const toast = new bootstrap.Toast(el, { delay: 3500 });
  toast.show();
  el.addEventListener('hidden.bs.toast', () => el.remove());
}
