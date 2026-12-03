// EXT_disjoint_timer_query provides GPU nanoseconds. Some implementations expose elapsed queries only.
bool ProfileStages = false, StageTimerChecked = false, StageElapsedOpen = false;
GLint StageTimestampBits = 0;
GpuStageList TimedStages;
std::array<GLuint, GpuStageList::Capacity * 2> StageQueries{};
void (EVANS_GL_CALL* StageGenQueries)(GLsizei, GLuint*) = nullptr;
void (EVANS_GL_CALL* StageDeleteQueries)(GLsizei, const GLuint*) = nullptr;
void (EVANS_GL_CALL* StageQueryCounter)(GLuint, GLenum) = nullptr;
void (EVANS_GL_CALL* StageBeginQuery)(GLenum, GLuint) = nullptr;
void (EVANS_GL_CALL* StageEndQuery)(GLenum) = nullptr;
void (EVANS_GL_CALL* StageGetResult)(GLuint, GLenum, std::uint64_t*) = nullptr;
static constexpr GLenum StageTimestamp = 0x8E28, StageElapsed = 0x88BF, StageDisjoint = 0x8FBB;
void DestroyStageTiming()
{
    if (StageDeleteQueries && StageQueries[0])
    {
        StageDeleteQueries(GLsizei(StageQueries.size()), StageQueries.data());
    }
    StageQueries = {};
    StageTimerChecked = false;
    StageElapsedOpen = false;
    StageTimestampBits = 0;
}
void StartStageTiming()
{
    TimedStages.Count = 0;
    if (!ProfileStages)
    {
        return;
    }
    if (!StageTimerChecked)
    {
        StageTimerChecked = true;
        const unsigned char* extensions = GlGetString(GL_EXTENSIONS);
        if (!extensions || !std::strstr(reinterpret_cast<const char*>(extensions), "GL_EXT_disjoint_timer_query"))
        {
            return;
        }
        // Extension procedures are optional even when an ES3 core query object API exists.
        StageGenQueries = reinterpret_cast<decltype(StageGenQueries)>(EglGetProcAddress("glGenQueriesEXT"));
        StageDeleteQueries = reinterpret_cast<decltype(StageDeleteQueries)>(EglGetProcAddress("glDeleteQueriesEXT"));
        StageQueryCounter = reinterpret_cast<decltype(StageQueryCounter)>(EglGetProcAddress("glQueryCounterEXT"));
        StageBeginQuery = reinterpret_cast<decltype(StageBeginQuery)>(EglGetProcAddress("glBeginQueryEXT"));
        StageEndQuery = reinterpret_cast<decltype(StageEndQuery)>(EglGetProcAddress("glEndQueryEXT"));
        StageGetResult = reinterpret_cast<decltype(StageGetResult)>(EglGetProcAddress("glGetQueryObjectui64vEXT"));
        using GetQuery = void (EVANS_GL_CALL*)(GLenum, GLenum, GLint*);
        const GetQuery getQuery = reinterpret_cast<GetQuery>(EglGetProcAddress("glGetQueryivEXT"));
        if (!getQuery || !StageGenQueries || !StageDeleteQueries || !StageGetResult)
        {
            return;
        }
        constexpr GLenum CounterBits = 0x8864;
        GLint elapsedBits = 0;
        getQuery(StageElapsed, CounterBits, &elapsedBits);
        if (StageQueryCounter)
        {
            getQuery(StageTimestamp, CounterBits, &StageTimestampBits);
        }
        if (StageTimestampBits > 0 || (elapsedBits > 0 && StageBeginQuery && StageEndQuery))
        {
            StageGenQueries(GLsizei(StageQueries.size()), StageQueries.data());
        }
    }
    if (StageQueries[0])
    {
        GLint previousDisjoint = 0;
        GlGetIntegerv(StageDisjoint, &previousDisjoint);
    }
}
int BeginGpuStage(const char* name)
{
    if (!ProfileStages || !FrameOpen || !StageQueries[0] || StageElapsedOpen)
    {
        return -1;
    }
    const int slot = TimedStages.Add(name);
    if (slot >= 0)
    {
        if (StageTimestampBits > 0)
        {
            StageQueryCounter(StageQueries[slot * 2], StageTimestamp);
        }
        else
        {
            StageBeginQuery(StageElapsed, StageQueries[slot * 2]);
            StageElapsedOpen = true;
        }
    }
    return slot;
}
void EndGpuStage(unsigned slot)
{
    if (StageElapsedOpen)
    {
        StageEndQuery(StageElapsed);
        StageElapsedOpen = false;
    }
    else
    {
        StageQueryCounter(StageQueries[slot * 2 + 1], StageTimestamp);
    }
}
void ReadStageTiming()
{
    constexpr GLenum QueryResult = 0x8866;
    std::array<std::uint64_t, GpuStageList::Capacity> elapsed{};
    for (unsigned i = 0; i < TimedStages.Count; ++i)
    {
        StageGetResult(StageQueries[i * 2], QueryResult, &elapsed[i]);
        if (StageTimestampBits > 0)
        {
            std::uint64_t end = 0;
            StageGetResult(StageQueries[i * 2 + 1], QueryResult, &end);
            const std::uint64_t mask = StageTimestampBits >= 64 ? UINT64_MAX : (std::uint64_t(1) << StageTimestampBits) - 1;
            elapsed[i] = (end - elapsed[i]) & mask;
        }
    }
    if (TimedStages.Count)
    {
        GLint disjoint = 0;
        GlGetIntegerv(StageDisjoint, &disjoint);
        if (!disjoint)
        {
            for (unsigned i = 0; i < TimedStages.Count; ++i)
            {
                TimedStages.Publish(i, double(elapsed[i]) * 1.0e-6, PendingFrame.Statistics,
                                    PendingFrame.Statistics.FrameNumber);
            }
        }
    }
}
