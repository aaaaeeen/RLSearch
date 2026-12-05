import Chart from "chart.js";

export const QUESTION_WINDOW = 30;

export function trainingChartAxes(yLabel, integerTicks = false) {
    return {
        responsive: true,
        scales: {
            xAxes: [{
                scaleLabel: { display: false },
                ticks: { autoSkip: false, maxRotation: 60, minRotation: 45 }
            }],
            yAxes: [{
                scaleLabel: { display: true, labelString: yLabel },
                ticks: integerTicks ? { precision: 0, beginAtZero: true } : {}
            }]
        }
    };
}

export function createQuestionChart(ctx, labels = [], counts = []) {
    return new Chart(ctx, {
        type: "line",
        data: { labels, datasets: [{
            label: "Number of Questions", data: counts,
            borderColor: "rgba(255, 99, 132, 1)", borderWidth: 2, fill: false, tension: 0
        }] },
        options: trainingChartAxes("Number of questions", true)
    });
}
