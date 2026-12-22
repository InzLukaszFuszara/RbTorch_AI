import { createContext, useContext } from 'react';

const messages = {
  pl: {
    title: 'Tutoriale RbTorch_AI',
    lead: 'Naucz się PyTorch w Ruby: od pierwszego tensora po własne operatory i transformer.',
    install: 'Instalacja',
    start: 'Zacznij od instalacji',
    list: 'Lista tutoriali',
    basic: 'Podstawowy',
    intermediate: 'Średnio zaawansowany',
    expert: 'Ekspercki',
    basicLead: 'Tensory, gradienty i pierwszy wytrenowany model.',
    intermediateLead: 'Dane, sieci splotowe i rekurencyjne, Numo i Polars.',
    expertLead: 'Własne gradienty i operatory, TorchScript, transformer.',
    done: 'ukończone',
    markDone: 'Oznacz jako ukończony',
    markUndone: 'Oznacz jako nieukończony',
    howTo: (file) => (
      <>
        Utwórz pusty plik <code>{file}</code>. Kod każdego kroku dopisz na jego końcu i uruchom całość poleceniem{' '}
        <code>ruby {file}</code>. Pod kodem widzisz, co wypisze ten krok.
      </>
    ),
    requires: 'Potrzebne dodatkowe gemy:',
    copy: 'Kopiuj',
    copied: 'Skopiowano',
    download: 'Pobierz cały plik',
    output: 'Wynik',
    exercise: 'Ćwiczenie',
    solution: 'Pokaż rozwiązanie',
    solutionHint: 'Dopisz rozwiązanie na końcu pliku.',
    previous: 'Poprzedni',
    next: 'Następny',
    step: 'Krok',
    theme: 'Zmień motyw',
    missing: 'Nie ma takiej strony.',
    source: 'Kod źródłowy',
    license: 'Kod przykładów: GPL-3.0-only. Teksty: CC BY-SA 4.0.',
  },
  en: {
    title: 'RbTorch_AI tutorials',
    lead: 'Learn PyTorch in Ruby: from your first tensor to custom operators and a transformer.',
    install: 'Installation',
    start: 'Start with installation',
    list: 'Tutorial list',
    basic: 'Basic',
    intermediate: 'Intermediate',
    expert: 'Expert',
    basicLead: 'Tensors, gradients and your first trained model.',
    intermediateLead: 'Data, convolutional and recurrent networks, Numo and Polars.',
    expertLead: 'Custom gradients and operators, TorchScript, a transformer.',
    done: 'completed',
    markDone: 'Mark as completed',
    markUndone: 'Mark as not completed',
    howTo: (file) => (
      <>
        Create an empty file named <code>{file}</code>. Add the code of each step at the end of it and run the whole
        file with <code>ruby {file}</code>. Below the code you can see what that step prints.
      </>
    ),
    requires: 'Additional gems needed:',
    copy: 'Copy',
    copied: 'Copied',
    download: 'Download the whole file',
    output: 'Output',
    exercise: 'Exercise',
    solution: 'Show the solution',
    solutionHint: 'Add the solution at the end of the file.',
    previous: 'Previous',
    next: 'Next',
    step: 'Step',
    theme: 'Change theme',
    missing: 'There is no such page.',
    source: 'Source code',
    license: 'Example code: GPL-3.0-only. Texts: CC BY-SA 4.0.',
  },
};

export const LANGUAGES = Object.keys(messages);

const Language = createContext('pl');
export const LanguageProvider = Language.Provider;

export function useLanguage() {
  const lang = useContext(Language);
  return { lang, t: messages[lang] };
}
