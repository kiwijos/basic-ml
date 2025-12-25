async function trainModel(dataset) {
    const output = document.getElementById('output');
    const resultsArea = document.getElementById('results-area');
    const buttons = document.querySelectorAll('button');

    // UI State: Loading
    resultsArea.classList.remove('hidden');
    output.textContent = `Training on ${dataset} dataset...`;
    buttons.forEach(btn => btn.disabled = true);

    try {
        const response = await fetch(`/api/classification/train?dataset=${dataset}`);
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();
        
        // Format the output
        const formattedOutput = JSON.stringify(data, null, 2);
        output.textContent = formattedOutput;

    } catch (error) {
        output.textContent = `Error: ${error.message}`;
    } finally {
        // UI State: Ready
        buttons.forEach(btn => btn.disabled = false);
    }
}
