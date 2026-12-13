package dev.soloface.faces

import org.junit.Assert.*
import org.junit.Test

class MatchTest {
    private val query = floatArrayOf(1f,0f)
    private val known = mapOf("Alex" to listOf(query))
    @Test fun acceptsKnown() { assertEquals("Alex", match(query,known)) }
    @Test fun rejectsUnknown() { assertNull(match(floatArrayOf(0f,1f),known)) }
    @Test fun rejectsAmbiguous() { assertNull(match(query,known + ("Sam" to listOf(query)))) }
    @Test fun rejectsEmpty() { assertNull(match(query, emptyMap())) }
}
