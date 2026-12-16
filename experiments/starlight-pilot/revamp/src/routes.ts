import { lessonByRoute } from './course.mjs';

export const base = import.meta.env.BASE_URL.replace(/\/?$/, '/');
export function routeUrl(route: string) {
  return base + (route ? route.replace(/\/+$/, '') + '/' : '');
}

export function currentLesson(pathname: string) {
  const route = pathname.startsWith(base) ? pathname.slice(base.length) : '';
  return lessonByRoute.get(route.replace(/\/+$/, ''));
}
