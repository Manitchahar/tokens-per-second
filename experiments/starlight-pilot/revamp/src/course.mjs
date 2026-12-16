export const stages = [
  {
    "id": 1,
    "title": "Read one request",
    "proof": "Separate the first-token wait from the speed of the remaining answer."
  },
  {
    "id": 2,
    "title": "Serve one model",
    "proof": "Start a model or follow the fixture, then tell success from a broken stream."
  },
  {
    "id": 3,
    "title": "Measure a baseline",
    "proof": "Keep the workload fixed and produce a timing table someone else can repeat."
  },
  {
    "id": 4,
    "title": "Tune without breaking quality",
    "proof": "Change one setting, compare the result, and catch a planted wrong answer."
  },
  {
    "id": 5,
    "title": "Operate and hand off",
    "proof": "Leave a repeatable setup, a health check, a gate, and a rollback note."
  }
];

export const lessons = [
  {
    "id": "01",
    "route": "lessons/01-where-did-245-ms-go",
    "title": "Where did 245 milliseconds go?",
    "minutes": 10,
    "mode": "Browser",
    "stage": 1
  },
  {
    "id": "02",
    "route": "lessons/02-follow-a-token",
    "title": "Follow a token through the server",
    "minutes": 12,
    "mode": "Browser",
    "stage": 1
  },
  {
    "id": "03",
    "route": "lessons/03-read-a-stream",
    "title": "Read a streaming API response",
    "minutes": 15,
    "mode": "Browser",
    "stage": 1
  },
  {
    "id": "04",
    "route": "lessons/04-calculate-timing-in-python",
    "title": "Calculate timing in Python",
    "minutes": 20,
    "mode": "Python + fixture",
    "stage": 1
  },
  {
    "id": "05",
    "route": "lessons/05-check-and-pin",
    "title": "Check the environment and pin your stack",
    "minutes": 20,
    "mode": "Python + fixture",
    "stage": 2
  },
  {
    "id": "06",
    "route": "lessons/06-start-vllm",
    "title": "Start vLLM and list the model",
    "minutes": 30,
    "mode": "Fixture or CUDA lab",
    "stage": 2
  },
  {
    "id": "07",
    "route": "lessons/07-inspect-stream",
    "title": "Send and inspect a streamed request",
    "minutes": 25,
    "mode": "Fixture or CUDA lab",
    "stage": 2
  },
  {
    "id": "08",
    "route": "lessons/08-diagnose-a-request",
    "title": "Diagnose a failing request",
    "minutes": 20,
    "mode": "Fixture or CUDA lab",
    "stage": 2
  },
  {
    "id": "09",
    "route": "lessons/09-freeze-the-workload",
    "title": "Freeze the workload",
    "minutes": 15,
    "mode": "Browser + fixture",
    "stage": 3
  },
  {
    "id": "10",
    "route": "lessons/10-run-streaming-benchmark",
    "title": "Run a streaming benchmark",
    "minutes": 20,
    "mode": "Python + fixture",
    "stage": 3
  },
  {
    "id": "11",
    "route": "lessons/11-read-p95-and-errors",
    "title": "Read p95 without hiding failures",
    "minutes": 25,
    "mode": "Python + fixture",
    "stage": 3
  },
  {
    "id": "12",
    "route": "lessons/12-explain-the-tradeoff",
    "title": "Repeat and explain the tradeoff",
    "minutes": 20,
    "mode": "Python + fixture",
    "stage": 3
  },
  {
    "id": "13",
    "route": "lessons/13-compare-one-setting",
    "title": "Change one scheduler limit",
    "minutes": 18,
    "mode": "Browser + fixture",
    "stage": 4
  },
  {
    "id": "14",
    "route": "lessons/14-test-labeled-cases",
    "title": "Give the server an answer key",
    "minutes": 25,
    "mode": "Python + fixture",
    "stage": 4
  },
  {
    "id": "15",
    "route": "lessons/15-run-tuned-candidate",
    "title": "Run the tuned candidate",
    "minutes": 20,
    "mode": "Python + fixture",
    "stage": 4
  },
  {
    "id": "16",
    "route": "lessons/16-ship-or-reject",
    "title": "Decide whether to ship or reject",
    "minutes": 20,
    "mode": "Python + fixture",
    "stage": 4
  },
  {
    "id": "17",
    "route": "lessons/17-package-the-setup",
    "title": "Package the pinned setup",
    "minutes": 25,
    "mode": "Python + fixture",
    "stage": 5
  },
  {
    "id": "18",
    "route": "lessons/18-health-and-metrics",
    "title": "Health, readiness, logs, and metrics",
    "minutes": 22,
    "mode": "Python + fixture",
    "stage": 5
  },
  {
    "id": "19",
    "route": "lessons/19-cpu-ci-gpu-evidence",
    "title": "CPU CI and separate GPU evidence",
    "minutes": 25,
    "mode": "Python + fixture",
    "stage": 5
  },
  {
    "id": "20",
    "route": "lessons/20-rollback-and-release",
    "title": "Plan a rollback and write a release note",
    "minutes": 20,
    "mode": "Python + fixture",
    "stage": 5
  }
];

export const capstone = {
  id: 'capstone',
  route: 'capstone/inference-quality-gate',
  title: 'Inference Quality Gate',
  minutes: 45,
  mode: 'Python + fixture; GPU optional',
  stage: 5,
};

export const allLessons = [...lessons, capstone];
export const lessonByRoute = new Map(allLessons.map((lesson) => [lesson.route, lesson]));
export const lessonById = new Map(allLessons.map((lesson) => [lesson.id, lesson]));
