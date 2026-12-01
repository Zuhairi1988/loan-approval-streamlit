// Ramalan Linear SVC: skor = sum(coef * nilai_scaled) + intercept. Skor > 0 = Approved.
// `input` ialah objek ikut nama ciri, contoh { Married: 1, ApplicantIncome: 3600, ... }
window.predictLoan = function (input) {
  const M = window.MODEL;
  const contributions = M.features.map((name, i) => {
    const z = (input[name] - M.mean[i]) / M.scale[i];
    return { name, value: input[name], contribution: M.coef[i] * z };
  });
  const score = contributions.reduce((s, c) => s + c.contribution, M.intercept);
  return { score, label: score > 0 ? M.classes[1] : M.classes[0], contributions };
};
