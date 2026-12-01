export const strings = {
  ru: {
    title: "Wigner-стенд",
    subtitle: "Функция Вигнера из QuTiP, посчитанная в браузере",
    legendNeg: "W < 0",
    legendPos: "W > 0",

    state: "состояние",
    kindCoherent: "когерентное",
    kindCat: "кошка",
    kindFock: "фоковское",
    alpha: "alpha",
    fockIndex: "n",
    stateHint: "Начальное состояние в базисе Фока, N = 40 уровней. Дальше оно эволюционирует под H = chi·n².",

    time: "время",
    timeHint: "Один период 2π/chi. Полный оборот — это возвращение к исходному состоянию.",

    view: "вид",
    grid: "сетка",

    results: "результат",
    resultsHint: "⟨n⟩ и дисперсия — из амплитуд состояния. min, max и негативность — из сетки W на GPU.",
    statMean: "⟨n⟩",
    statVar: "var(n)",
    statMin: "min W",
    statMax: "max W",
    statNeg: "негативность",
    statIntegral: "∫W dx dy",

    export: "выгрузка",
    exportHint: "CSV — матрица W, как её возвращает qutip.wigner. JSON — сетка, параметры и моменты.",
    share: "Поделиться",

    profiler: "профайлер",
    profFrame: "кадр",
    profFps: "fps",
    profState: "состояние",
    profGpu: "GPU",
    profGrid: "сетка",
    profMode: "режим",

    parityTitle: "Сверка с QuTiP",
    parityText: "Числа ниже — максимальное расхождение с qutip.wigner на сетке 129×129, посчитанное прямо сейчас, в этой вкладке.",
    colCase: "состояние",
    colCpu: "CPU f64",
    colGpu: "GPU f32",
    checking: "считаю…",
    caseCoherent: "когерентное, α = 2",
    casePi4: "Kerr, χt = π/4",
    casePi2: "Kerr, χt = π/2",
    casePi: "Kerr, χt = π",
    caseCat: "кошка, α = 2",
    caseFock: "фоковское, n = 2",

    note: "CPU-путь — построчный порт рекурсии Кленшоу из qutip/wigner.py, во float64. GPU-путь — та же рекурсия в float32: ошибка около 1e-7 там, где |W| > 0.01, и она видна только в числителе, не на картинке.",
    cliNote: "тот же код из командной строки, без браузера",
    credit: "Неофициальный инструмент, не часть QuTiP. Алгоритм — из QuTiP (BSD-3-Clause). Делал с ИИ-ассистентом, числа сверял с QuTiP сам.",

    play: "запустить",
    pause: "пауза",
    badgeGpu: "GPU f32",
    badgeCpu: "CPU f64",
    noWebgpu: "WebGPU недоступен — считаю на CPU и показываю 2D",
    downloaded: "файл сохранён",
  },

  en: {
    title: "Wigner bench",
    subtitle: "QuTiP's Wigner function, computed in the browser",
    legendNeg: "W < 0",
    legendPos: "W > 0",

    state: "state",
    kindCoherent: "coherent",
    kindCat: "cat",
    kindFock: "Fock",
    alpha: "alpha",
    fockIndex: "n",
    stateHint: "Initial state in the Fock basis, N = 40 levels. It then evolves under H = chi·n².",

    time: "time",
    timeHint: "One period is 2π/chi. A full turn brings the state back to where it started.",

    view: "view",
    grid: "grid",

    results: "result",
    resultsHint: "⟨n⟩ and the variance come from the state amplitudes. min, max and the negativity come from the W grid on the GPU.",
    statMean: "⟨n⟩",
    statVar: "var(n)",
    statMin: "min W",
    statMax: "max W",
    statNeg: "negativity",
    statIntegral: "∫W dx dy",

    export: "export",
    exportHint: "CSV is the W matrix exactly as qutip.wigner returns it. JSON adds the grid, the parameters and the moments.",
    share: "Share",

    profiler: "profiler",
    profFrame: "frame",
    profFps: "fps",
    profState: "state",
    profGpu: "GPU",
    profGrid: "grid",
    profMode: "mode",

    parityTitle: "Checked against QuTiP",
    parityText: "The numbers below are the maximum difference from qutip.wigner on a 129×129 grid, computed just now in this tab.",
    colCase: "state",
    colCpu: "CPU f64",
    colGpu: "GPU f32",
    checking: "computing…",
    caseCoherent: "coherent, α = 2",
    casePi4: "Kerr, χt = π/4",
    casePi2: "Kerr, χt = π/2",
    casePi: "Kerr, χt = π",
    caseCat: "cat, α = 2",
    caseFock: "Fock, n = 2",

    note: "The CPU path is a line-by-line port of the Clenshaw recursion in qutip/wigner.py, in float64. The GPU path is the same recursion in float32: about 1e-7 where |W| > 0.01, and it shows up in the numerator, not in the picture.",
    cliNote: "the same code from the command line, no browser",
    credit: "Unofficial tool, not part of QuTiP. The algorithm is QuTiP's (BSD-3-Clause). Built with an AI assistant; the numbers were checked against QuTiP.",

    play: "play",
    pause: "pause",
    badgeGpu: "GPU f32",
    badgeCpu: "CPU f64",
    noWebgpu: "WebGPU is not available — computing on the CPU and showing 2D",
    downloaded: "file saved",
  },
};

export function detectLang() {
  const saved = localStorage.getItem("lang");
  if (saved === "ru" || saved === "en") return saved;
  return (navigator.language || "en").toLowerCase().startsWith("ru") ? "ru" : "en";
}
