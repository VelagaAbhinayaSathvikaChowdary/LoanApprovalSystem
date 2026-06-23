// SmartLoan AI - Dashboard Analytics with Chart.js
document.addEventListener("DOMContentLoaded", function() {
    
    // Check if the canvas element exists before trying to fetch and load charts
    const chartCanvas = document.getElementById("predictionChart");
    if (!chartCanvas) {
        return; // No chart element on this page (e.g. if database is empty or we are on another page)
    }

    console.log("Fetching dashboard statistics...");
    
    // Fetch stats from Flask REST API
    fetch("/api/stats")
        .then(response => {
            if (!response.ok) {
                throw new Error("Network response was not ok");
            }
            return response.json();
        })
        .then(data => {
            console.log("Stats retrieved:", data);
            
            // Generate approved vs rejected ratio pie chart
            renderPredictionChart(data.approved_count, data.rejected_count);
        })
        .catch(error => {
            console.error("Error loading dashboard charts:", error);
        });

    function renderPredictionChart(approved, rejected) {
        const ctx = chartCanvas.getContext("2d");
        
        new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: ['Approved Loans', 'Rejected Loans'],
                datasets: [{
                    data: [approved, rejected],
                    backgroundColor: [
                        'rgba(16, 185, 129, 0.85)', // Emerald Green
                        'rgba(239, 68, 68, 0.85)'   // Vibrant Red
                    ],
                    borderColor: [
                        '#10b981',
                        '#ef4444'
                    ],
                    borderWidth: 2,
                    hoverOffset: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: {
                            color: '#9ca3af',
                            font: {
                                family: "'Outfit', sans-serif",
                                size: 13,
                                weight: '500'
                            },
                            padding: 20
                        }
                    },
                    tooltip: {
                        callbacks: {
                            label: function(context) {
                                let label = context.label || '';
                                let value = context.raw || 0;
                                let total = approved + rejected;
                                let percentage = ((value / total) * 100).toFixed(1);
                                return ` ${label}: ${value} (${percentage}%)`;
                            }
                        }
                    }
                },
                cutout: '65%' // Creates a sleek doughnut style
            }
        });
    }
});
