// =========================================================
// STATE
// =========================================================

let currentMeetingId = null;
let eventSource = null;
let searchTimeout = null;
let statusChart = null;
let priorityChart = null;
let approvalChart = null;

// =========================================================
// ANALYTICS + CHARTS
// =========================================================

async function loadAnalytics() {
    try {
        const r = await fetch('/analytics');
        const d = await r.json();

        document.getElementById('meetingsCount').textContent = d.total_meetings;
        document.getElementById('tasksCount').textContent = d.total_tasks;
        document.getElementById('highPriority').textContent = d.high_priority;
        document.getElementById('completionRate').textContent = d.completion_rate + '%';
        document.getElementById('pendingApprovals').textContent = d.pending_approvals;
        document.getElementById('overdueTasks').textContent = d.overdue_tasks;

        renderCharts(d);

    } catch (e) {
        console.error('Analytics error', e);
    }
}

function renderCharts(d) {

    if (typeof Chart === 'undefined') {
        setTimeout(() => renderCharts(d), 200);
        return;
    }

    const defaults = {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: {
                position: 'bottom',
                labels: {
                    color: '#94a3b8',
                    font: { size: 11 },
                    padding: 12,
                    boxWidth: 12,
                }
            }
        }
    };

    const completed = Math.round((d.completion_rate / 100) * d.total_tasks);
    const pending = d.total_tasks - completed;

    // Status chart
    const statusCtx = document.getElementById('statusChart');
    if (statusChart) statusChart.destroy();
    statusChart = new Chart(statusCtx, {
        type: 'doughnut',
        data: {
            labels: ['Completed', 'Pending / In Progress'],
            datasets: [{
                data: [completed, pending],
                backgroundColor: ['#22c55e', '#334155'],
                borderColor: ['#16a34a', '#475569'],
                borderWidth: 2,
            }]
        },
        options: { ...defaults, cutout: '60%' }
    });

    // Priority chart
    const priorityCtx = document.getElementById('priorityChart');
    if (priorityChart) priorityChart.destroy();
    priorityChart = new Chart(priorityCtx, {
        type: 'doughnut',
        data: {
            labels: ['High', 'Medium / Low'],
            datasets: [{
                data: [
                    d.high_priority,
                    Math.max(0, d.total_tasks - d.high_priority)
                ],
                backgroundColor: ['#ef4444', '#334155'],
                borderColor: ['#dc2626', '#475569'],
                borderWidth: 2,
            }]
        },
        options: { ...defaults, cutout: '60%' }
    });

    // Approval chart
    const approvalCtx = document.getElementById('approvalChart');
    if (approvalChart) approvalChart.destroy();
    const approved = Math.max(0, d.total_meetings - d.pending_approvals);
    approvalChart = new Chart(approvalCtx, {
        type: 'doughnut',
        data: {
            labels: ['Approved', 'Pending'],
            datasets: [{
                data: [approved, d.pending_approvals],
                backgroundColor: ['#38bdf8', '#f59e0b'],
                borderColor: ['#0ea5e9', '#d97706'],
                borderWidth: 2,
            }]
        },
        options: { ...defaults, cutout: '60%' }
    });
}

// =========================================================
// UPLOAD
// =========================================================

async function uploadAudio() {

    const fileInput = document.getElementById('audioFile');
    const statusEl = document.getElementById('uploadStatus');

    if (!fileInput.files.length) {
        alert('Please select an audio file first');
        return;
    }

    const formData = new FormData();
    formData.append('file', fileInput.files[0]);

    statusEl.textContent = '⏳ Uploading...';

    try {
        const r = await fetch('/upload', { method: 'POST', body: formData });
        if (!r.ok) throw new Error('Upload failed');

        const data = await r.json();
        currentMeetingId = data.meeting_id;

        statusEl.textContent = `✅ Uploaded — Meeting ID: ${data.meeting_id}`;

        showPipeline();
        startSSE(data.meeting_id);

    } catch (e) {
        statusEl.textContent = '❌ Upload failed — check console';
        console.error(e);
    }
}

// =========================================================
// SSE
// =========================================================

function showPipeline() {
    document.getElementById('pipelineBox').style.display = 'block';
}

function startSSE(meetingId) {

    if (eventSource) eventSource.close();

    eventSource = new EventSource(`/stream/${meetingId}`);

    eventSource.onmessage = function (e) {

        const data = JSON.parse(e.data);

        if (data.done) {
            eventSource.close();
            loadMeetings();
            loadAnalytics();
            document.getElementById('uploadStatus').textContent =
                '✅ Processing complete! See meetings below.';
            return;
        }

        if (data.steps) renderPipelineSteps(data.steps);

        if (data.status === 'failed') {
            eventSource.close();
            document.getElementById('uploadStatus').textContent =
                '❌ Pipeline failed. Check server logs.';
        }
    };

    eventSource.onerror = function () {
        eventSource.close();
    };
}

function renderPipelineSteps(steps) {
    if (!steps || !steps.length) return;
    const container = document.getElementById('pipelineSteps');
    container.innerHTML = steps.map(s => `
        <div class="step">
            <div class="step-dot ${s.status}"></div>
            <span class="step-name">${s.step_name}</span>
            <span class="step-msg">${s.message || ''}</span>
        </div>
    `).join('');
}

// =========================================================
// SEARCH
// =========================================================

function handleSearch(value) {

    clearTimeout(searchTimeout);

    const clearBtn = document.getElementById('clearBtn');
    const searchResults = document.getElementById('searchResults');
    const meetingsList = document.getElementById('meetingsList');

    if (!value || value.trim().length < 2) {
        clearBtn.style.display = 'none';
        searchResults.style.display = 'none';
        meetingsList.style.display = 'block';
        return;
    }

    clearBtn.style.display = 'inline-block';

    searchTimeout = setTimeout(async () => {
        try {
            const r = await fetch(`/search?q=${encodeURIComponent(value)}`);
            const data = await r.json();

            meetingsList.style.display = 'none';
            searchResults.style.display = 'block';

            renderSearchResults(data.results, data.query);

        } catch (e) {
            console.error('Search error', e);
        }
    }, 400);
}

function renderSearchResults(results, query) {

    const container = document.getElementById('searchResultsList');

    if (!results.length) {
        container.innerHTML = `
            <p style="color:#64748b;padding:16px">
                No results found for "<b>${query}</b>"
            </p>
        `;
        return;
    }

    container.innerHTML = `
        <p style="color:#64748b;font-size:13px;margin-bottom:12px">
            ${results.length} result(s) for "<b style="color:white">${query}</b>"
        </p>
        ${results.map(m => `
            <div class="meeting-card">
                <div class="meeting-header">
                    <div>
                        <div style="font-weight:bold">${m.id}</div>
                        <div style="color:#475569;font-size:13px">
                            ${(m.created_at || '').split('T')[0]}
                        </div>
                    </div>
                    <div style="display:flex;gap:8px">
                        <span class="badge ${m.status}">${m.status}</span>
                        <span class="badge ${m.approval_status}">
                            ${m.approval_status}
                        </span>
                    </div>
                </div>
                ${m.summary ? `
                    <div class="summary-text">${m.summary}</div>
                ` : ''}
                ${m.snippet ? `
                    <div class="snippet-box">
                        <span style="color:#64748b;font-size:11px">
                            📄 Transcript match:
                        </span>
                        <br>
                        ${highlightMatch(m.snippet, query)}
                    </div>
                ` : ''}
                <div style="margin-top:10px">
                    <a href="/meetings/${m.id}/export/pdf" target="_blank">
                        <button style="background:#1e40af;color:white">
                            📥 Export PDF
                        </button>
                    </a>
                </div>
            </div>
        `).join('')}
    `;
}

function highlightMatch(text, query) {
    const regex = new RegExp(`(${query})`, 'gi');
    return text.replace(regex,
        '<mark style="background:#fef08a;color:#020617;border-radius:2px">$1</mark>'
    );
}

function clearSearch() {
    document.getElementById('searchInput').value = '';
    document.getElementById('clearBtn').style.display = 'none';
    document.getElementById('searchResults').style.display = 'none';
    document.getElementById('meetingsList').style.display = 'block';
}

// =========================================================
// MEETINGS
// =========================================================

async function loadMeetings() {
    try {
        const r = await fetch('/meetings?page=1&limit=20');
        const data = await r.json();
        renderMeetings(data.meetings);
    } catch (e) {
        console.error('Meetings error', e);
    }
}

function renderMeetings(meetings) {

    const container = document.getElementById('meetingsList');

    if (!meetings || !meetings.length) {
        container.innerHTML =
            '<p style="color:#64748b">No meetings yet. Upload audio above.</p>';
        return;
    }

    container.innerHTML = meetings.map(m => `
        <div class="meeting-card">

            <div class="meeting-header">
                <div>
                    <div style="font-weight:bold;font-size:15px">${m.id}</div>
                    <div style="color:#475569;font-size:13px;margin-top:2px">
                        ${m.created_at ? m.created_at.split('T')[0] : ''}
                    </div>
                </div>
                <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
                    <span class="badge ${m.status}">${m.status}</span>
                    <span class="badge ${m.approval_status}">
                        ${m.approval_status}
                    </span>
                    <a href="/meetings/${m.id}/export/pdf" target="_blank">
                        <button style="background:#1e40af;color:white;
                                       padding:6px 12px;font-size:12px;margin:0">
                            📥 PDF
                        </button>
                    </a>
                </div>
            </div>

            ${m.summary ? `
                <div class="summary-text">${m.summary}</div>
            ` : ''}

            ${m.transcript ? `
                <button onclick="toggleTranscript('${m.id}')"
                        style="background:#1e293b;color:#94a3b8;
                               border:1px solid #334155;margin-bottom:12px">
                    📄 View Transcript
                </button>
                <div id="transcript-${m.id}"
                     style="display:none" class="transcript-box">
                    ${m.transcript.split('\n').map(line =>
                        `<div class="transcript-line">${line}</div>`
                    ).join('')}
                </div>
            ` : ''}

            ${m.tasks && m.tasks.length ? `
                <div style="font-size:13px;color:#64748b;margin-bottom:10px">
                    Tasks (${m.tasks.length})
                </div>
                <div class="tasks-grid">
                    ${m.tasks.map(t => renderTask(t)).join('')}
                </div>
            ` : ''}

        </div>
    `).join('');
}

function toggleTranscript(meetingId) {
    const el = document.getElementById(`transcript-${meetingId}`);
    el.style.display = el.style.display === 'none' ? 'block' : 'none';
}

function renderTask(t) {
    return `
        <div class="task-card ${t.priority}">
            <div class="task-title">${t.task}</div>
            <div class="task-meta">👤 ${t.owner}</div>
            <div class="task-meta">🏷️ ${t.priority} Priority</div>
            ${t.deadline ? `<div class="task-meta">📅 ${t.deadline}</div>` : ''}
            ${t.is_overdue ? `
                <div class="task-meta" style="color:#ef4444">⚠️ Overdue</div>
            ` : ''}
            <div>
                <span class="task-status ${t.status}">
                    ${t.status.replace('_', ' ')}
                </span>
            </div>
            <div class="task-actions">
                <button onclick="setTaskStatus(${t.id}, 'in_progress')">
                    Start
                </button>
                <button class="success"
                        onclick="setTaskStatus(${t.id}, 'completed')">
                    Complete
                </button>
                <button onclick="openEditModal(
                    ${t.id},
                    '${escapeQuotes(t.task)}',
                    '${escapeQuotes(t.owner)}',
                    '${t.priority}',
                    '${t.deadline || ''}'
                )">✏️ Edit</button>
                <button class="danger" onclick="deleteTask(${t.id})">
                    Delete
                </button>
            </div>
        </div>
    `;
}

function escapeQuotes(str) {
    if (!str) return '';
    return String(str).replace(/'/g, "\\'").replace(/"/g, '&quot;');
}

// =========================================================
// TASK ACTIONS
// =========================================================

async function setTaskStatus(taskId, status) {
    try {
        await fetch(`/tasks/${taskId}/status/${status}`, { method: 'POST' });
        loadMeetings();
        loadAnalytics();
    } catch (e) {
        console.error(e);
    }
}

async function deleteTask(taskId) {
    if (!confirm('Delete this task?')) return;
    try {
        await fetch(`/tasks/${taskId}`, { method: 'DELETE' });
        loadMeetings();
        loadAnalytics();
    } catch (e) {
        console.error(e);
    }
}

// =========================================================
// TASK EDIT MODAL
// =========================================================

function openEditModal(id, task, owner, priority, deadline) {
    document.getElementById('editTaskId').value = id;
    document.getElementById('editTaskText').value = task;
    document.getElementById('editOwner').value = owner;
    document.getElementById('editPriority').value = priority;
    document.getElementById('editDeadline').value = deadline;
    document.getElementById('editModal').style.display = 'flex';
}

function closeEditModal() {
    document.getElementById('editModal').style.display = 'none';
}

async function saveTaskEdit() {
    const id = document.getElementById('editTaskId').value;
    const payload = {
        task: document.getElementById('editTaskText').value,
        owner: document.getElementById('editOwner').value,
        priority: document.getElementById('editPriority').value,
        deadline: document.getElementById('editDeadline').value || null,
    };

    try {
        await fetch(`/tasks/${id}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
        closeEditModal();
        loadMeetings();
        loadAnalytics();
    } catch (e) {
        console.error(e);
    }
}

// =========================================================
// EMPLOYEES
// =========================================================

async function loadEmployees() {
    try {
        const r = await fetch('/employees');
        const employees = await r.json();
        renderEmployees(employees);
    } catch (e) {
        console.error(e);
    }
}

function renderEmployees(employees) {
    const container = document.getElementById('employeeList');

    if (!employees.length) {
        container.innerHTML =
            '<p style="color:#64748b;font-size:14px">No employees added yet.</p>';
        return;
    }

    container.innerHTML = employees.map(e => `
        <div class="employee-item">
            <div class="employee-info">
                <strong>${e.name}</strong>
                <span>${e.email}</span>
                <span>${e.department}</span>
                <span>${e.role}</span>
            </div>
            <button class="danger" onclick="deleteEmployee(${e.id})">
                Remove
            </button>
        </div>
    `).join('');
}

async function addEmployee() {
    const name  = document.getElementById('empName').value.trim();
    const email = document.getElementById('empEmail').value.trim();
    const dept  = document.getElementById('empDept').value.trim();
    const role  = document.getElementById('empRole').value.trim();

    if (!name || !email) {
        alert('Name and email are required');
        return;
    }

    try {
        const r = await fetch('/employees', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name, email, department: dept, role }),
        });

        if (!r.ok) {
            const err = await r.json();
            alert(err.detail || 'Failed to add employee');
            return;
        }

        document.getElementById('empName').value = '';
        document.getElementById('empEmail').value = '';
        document.getElementById('empDept').value = '';
        document.getElementById('empRole').value = '';

        loadEmployees();

    } catch (e) {
        console.error(e);
    }
}

async function deleteEmployee(id) {
    if (!confirm('Remove this employee?')) return;
    try {
        await fetch(`/employees/${id}`, { method: 'DELETE' });
        loadEmployees();
    } catch (e) {
        console.error(e);
    }
}

// =========================================================
// INIT
// =========================================================

loadAnalytics();
loadMeetings();
loadEmployees();