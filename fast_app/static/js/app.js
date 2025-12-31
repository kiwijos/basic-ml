function toggleValidationParams() {
    const valType = document.getElementById('validation-select').value;
    document.getElementById('param-split').style.display = valType === 'split' ? 'block' : 'none';
    document.getElementById('param-kfold').style.display = valType === 'k_fold' ? 'block' : 'none';
}

async function trainModel() {
    const datasetSelect = document.getElementById('dataset-select');
    const methodSelect = document.getElementById('method-select');
    const validationSelect = document.getElementById('validation-select');
    
    const output = document.getElementById('output');
    const resultsArea = document.getElementById('results-area');
    const trainBtn = document.getElementById('btn-train');

    const dataset = datasetSelect.value;
    const method = methodSelect.value;
    const validationType = validationSelect.value;

    if (!dataset) {
        alert('Please select a dataset first.');
        return;
    }

    // Construct Request Body
    const requestBody = {
        dataset: dataset,
        algorithm: {
            type: method
        },
        validation: {
            type: validationType
        }
    };

    // Add random state
    const randomStateInput = document.getElementById('random-state');
    const randomState = randomStateInput.value ? parseInt(randomStateInput.value) : 42;
    requestBody.validation.random_state = randomState;

    // Add specific validation params
    if (validationType === 'split') {
        requestBody.validation.test_size = parseFloat(document.getElementById('test-size').value);
    } else if (validationType === 'k_fold') {
        requestBody.validation.k = parseInt(document.getElementById('k-folds').value);
    }

    // UI State: Loading
    resultsArea.classList.remove('hidden');
    output.innerHTML = `<div class="loading">Training <strong>${method}</strong> on <strong>${dataset}</strong> using <strong>${validationType}</strong>...</div>`;
    trainBtn.disabled = true;

    try {
        const response = await fetch('/api/classification/train', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(requestBody)
        });
        
        if (!response.ok) {
            const errData = await response.json();
            throw new Error(errData.detail || `HTTP error! status: ${response.status}`);
        }

        const data = await response.json();
        
        // Build HTML output
        let html = '<div class="results-container">';
        
        // Left column: Stats
        html += `
            <div class="stats-column">
                <h3 class="panel-heading">Results</h3>
                <div class="stats-panel">
                    <div class="stats-grid">
                        <strong class="text-muted">Dataset:</strong> 
                        <span>${data.dataset}</span>
                        
                        <strong class="text-muted">Method:</strong> 
                        <span>${method.replace('_', ' ')}</span>

                        <strong class="text-muted">Validation:</strong> 
                        <span>${validationType === 'split' ? 'Train/Test Split' : 'K-Fold Cross Validation'}</span>

                        <strong class="text-muted">Samples:</strong> 
                        <span>${data.results.type === 'split' ? data.results.test_samples : data.results.num_folds + ' folds'}</span>
                        
                        <strong class="text-muted">Features:</strong> 
                        <span>${data.num_features}</span>

                        <strong class="text-muted">Accuracy:</strong> 
                        <span class="text-success">${(data.results.metrics.accuracy * 100).toFixed(2)}%</span>
                        
                        ${data.results.type === 'k_fold' ? `
                            <strong class="text-muted">Std Dev:</strong>
                            <span>±${(data.results.std_accuracy * 100).toFixed(2)}%</span>

                            <div class="folds-container">
                                <details>
                                    <summary class="folds-summary">Folds Results</summary>
                                    <ul class="folds-list">
                                        ${data.results.fold_metrics.map((m, i) => `
                                            <li class="fold-item">
                                                <span>Fold ${i+1}:</span>
                                                <span class="fold-score">${(m.accuracy * 100).toFixed(2)}%</span>
                                            </li>
                                        `).join('')}
                                    </ul>
                                </details>
                            </div>
                        ` : ''}
                    </div>
                </div>
            </div>
        `;

        // Right column: Confusion Matrix
        if (data.confusion_matrix) {
            html += '<div class="matrix-column">';
            html += renderConfusionMatrix(data.confusion_matrix.matrix, data.confusion_matrix.labels);
            html += '</div>';
        }
        
        html += '</div>'; // End flex container

        output.innerHTML = html;

    } catch (error) {
        output.innerHTML = `<div class="error">Error: ${error.message}</div>`;
    } finally {
        // UI State: Ready
        trainBtn.disabled = false;
    }
}

function renderConfusionMatrix(matrix, labels) {
    const classes = labels;
    
    let html = '<h3 class="panel-heading">Confusion Matrix</h3>';
    html += '<div class="matrix-container">';
    
    // Vertical "Actual" label
    html += '<div class="matrix-label-vertical">Actual Class</div>';
    
    html += '<div>';
    // Horizontal "Predicted" label
    html += '<div class="matrix-label-horizontal">Predicted Class</div>';
    
    html += '<table class="cm-table">';
    
    // Header row
    html += '<tr><th></th>'; // Empty top-left corner
    classes.forEach(cls => {
        html += `<th>${cls}</th>`;
    });
    html += '</tr>';
    
    // Data rows
    matrix.forEach((row, i) => {
        html += '<tr>';
        html += `<td class="cm-label">${classes[i]}</td>`; // Row label (Actual)
        row.forEach((cell, j) => {
            // Highlight diagonal
            const className = i === j ? ' class="cm-diagonal"' : '';
            html += `<td${className}>${cell}</td>`;
        });
        html += '</tr>';
    });
    
    html += '</table>';
    html += '</div></div>';
    return html;
}
