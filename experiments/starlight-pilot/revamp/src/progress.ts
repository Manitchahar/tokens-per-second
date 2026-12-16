import { allLessons, lessons } from './course.mjs';
import { routeUrl } from './routes';

const key = 'tps:revamp:v1';
const valid = new Set(allLessons.map((lesson) => lesson.id));
type State = { completed: string[]; last: string };
let memory: State = { completed: [], last: '' };

function load(): State {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return memory;
    const p = JSON.parse(raw);
    if (!p || typeof p !== 'object') return memory;
    return {
      completed: Array.isArray(p.completed) ? [...new Set<string>(p.completed.filter((id: unknown) => typeof id === 'string' && valid.has(id)))] : [],
      last: typeof p.last === 'string' && valid.has(p.last) ? p.last : '',
    };
  } catch {
    return memory;
  }
}
function save(state: State) {
  memory = state;
  try {
    localStorage.setItem(key, JSON.stringify(state));
    return true;
  } catch {
    return false;
  }
}
export function initProgress() {
  const marker = document.querySelector<HTMLElement>('[data-revamp-lesson]');
  const current = marker?.dataset.revampLesson ?? '';
  const button = document.querySelector<HTMLButtonElement>('[data-revamp-complete]');
  const status = document.querySelector<HTMLElement>('[data-revamp-status]');
  const resume = document.querySelector<HTMLAnchorElement>('[data-revamp-resume]');
  let state = load();
  if (valid.has(current)) {
    state = { ...state, last: current };
    save(state);
  }
  function paint() {
    for (const p of document.querySelectorAll<HTMLElement>('[data-revamp-stage]')) {
      const stage = Number(p.dataset.revampStage);
      const items = stage === 0 ? lessons : lessons.filter((l) => l.stage === stage);
      const done = items.filter((l) => state.completed.includes(l.id)).length;
      p.textContent = done + '/' + items.length + ' complete';
    }
    if (button) {
      const done = state.completed.includes(current);
      button.setAttribute('aria-pressed', String(done));
      button.textContent = done ? 'Completed · Undo' : current === 'capstone' ? 'Mark capstone complete' : 'Mark lesson complete';
      button.hidden = false;
    }
    if (resume) {
      const next = allLessons.find((l) => l.id === state.last);
      if (next) {
        resume.href = routeUrl(next.route);
        resume.textContent = 'Resume · ' + next.title;
        resume.hidden = false;
      }
    }
  }
  button?.addEventListener('click', () => {
    if (!valid.has(current)) return;
    const done = state.completed.includes(current);
    state = {
      completed: done ? state.completed.filter((id) => id !== current) : [...state.completed, current],
      last: current,
    };
    const saved = save(state);
    if (status) status.textContent = !saved ? 'Storage is unavailable. This change only lasts on this page.' : done ? 'Completion cleared.' : 'Progress saved in this browser.';
    paint();
  });
  window.addEventListener('storage', (event) => {
    if (event.key !== key) return;
    state = load();
    paint();
  });
  paint();
}
