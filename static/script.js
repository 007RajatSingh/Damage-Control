document.addEventListener('DOMContentLoaded', () => {

    // --- TAB SWITCHING LOGIC ---
    const tabBtns = document.querySelectorAll('.tab-btn');
    const views = document.querySelectorAll('.view');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            tabBtns.forEach(b => b.classList.remove('active'));
            views.forEach(v => v.classList.remove('active'));

            btn.classList.add('active');
            const targetId = btn.getAttribute('data-target');
            document.getElementById(targetId).classList.add('active');
        });
    });

    // --- DIRECTORY PICKER LOGIC ---
    const dirBtns = document.querySelectorAll('.dir-picker-btn');
    dirBtns.forEach(btn => {
        btn.addEventListener('click', async () => {
            const targetInputId = btn.getAttribute('data-target');
            const inputElement = document.getElementById(targetInputId);

            // Give visual feedback
            const originalText = btn.innerHTML;
            btn.innerHTML = '⏳';
            btn.disabled = true;

            try {
                const response = await fetch('/api/select_directory');
                const data = await response.json();

                if (data.path) {
                    inputElement.value = data.path;
                } else if (data.error && data.error !== "Selection cancelled") {
                    alert("Error selecting directory: " + data.error);
                }
            } catch (err) {
                console.error("Directory picker error:", err);
                alert("Could not connect to the local server directory picker.");
            } finally {
                btn.innerHTML = originalText;
                btn.disabled = false;
            }
        });
    });

    // --- TERMINAL STREAMING LOGIC ---
    const terminalOutput = document.getElementById('terminal-output');
    const statusIndicator = document.querySelector('.status-indicator');

    let currentEventSource = null;

    function startStream(url) {
        // Clear terminal
        terminalOutput.innerHTML = '';
        statusIndicator.textContent = 'Running';
        statusIndicator.classList.add('running');

        // Close previous stream if exists
        if (currentEventSource) {
            currentEventSource.close();
        }

        // Initialize Server-Sent Events
        currentEventSource = new EventSource(url);

        currentEventSource.onmessage = (event) => {
            const data = event.data;

            // Check for termination signals from Python backend
            if (data.includes('[DONE]')) {
                currentEventSource.close();
                statusIndicator.textContent = 'Completed';
                statusIndicator.classList.remove('running');
                appendLog(data.replace('[DONE]', ''), 'success');
                reEnableButtons();
                return;
            }
            if (data.includes('[ERROR]') || data.includes('[CRITICAL ERROR]')) {
                currentEventSource.close();
                statusIndicator.textContent = 'Failed';
                statusIndicator.classList.remove('running');
                appendLog(data, 'error');
                reEnableButtons();
                return;
            }

            appendLog(data);
        };

        currentEventSource.onerror = (error) => {
            appendLog('[Stream Error] Connection lost.', 'error');
            currentEventSource.close();
            statusIndicator.textContent = 'Error';
            statusIndicator.classList.remove('running');
            reEnableButtons();
        };
    }

    function appendLog(text, type = '') {
        const span = document.createElement('span');
        if (type) span.classList.add(type);

        span.textContent = text + '\n';
        terminalOutput.appendChild(span);

        // Auto-scroll to bottom
        terminalOutput.scrollTop = terminalOutput.scrollHeight;
    }

    function disableButtons() {
        document.querySelectorAll('.run-btn').forEach(btn => btn.disabled = true);
    }

    function reEnableButtons() {
        document.querySelectorAll('.run-btn').forEach(btn => btn.disabled = false);
    }

    // --- FORM SUBMIT HANDLERS ---

    // 1. Semantic Text Search
    document.getElementById('form-text').addEventListener('submit', (e) => {
        e.preventDefault();
        const fd = new FormData(e.target);

        // Query Params construction
        const searchParams = new URLSearchParams({
            source: fd.get('source'),
            query: fd.get('query'),
            doc_threshold: fd.get('doc_threshold'),
            sent_threshold: fd.get('sent_threshold'),
            report: fd.get('report')
        });

        disableButtons();
        startStream(`/api/search/text?${searchParams.toString()}`);
    });

    // 2. CLIP Image Search
    document.getElementById('form-image').addEventListener('submit', (e) => {
        e.preventDefault();
        const fd = new FormData(e.target);

        const searchParams = new URLSearchParams({
            source: fd.get('source'),
            dest: fd.get('dest'),
            query: fd.get('query'),
            threshold: fd.get('threshold')
        });

        disableButtons();
        startStream(`/api/search/image?${searchParams.toString()}`);
    });

    // 3. Deepfake Detection
    document.getElementById('form-deepfake').addEventListener('submit', (e) => {
        e.preventDefault();
        const fd = new FormData(e.target);

        const searchParams = new URLSearchParams({
            source: fd.get('source'),
            dest: fd.get('dest'),
            fps: fd.get('fps'),
            threshold: fd.get('threshold')
        });

        disableButtons();
        startStream(`/api/detect/deepfake?${searchParams.toString()}`);
    });

});
