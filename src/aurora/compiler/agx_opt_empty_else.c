/*
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "util/bitset.h"
#include "util/list.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_opcodes.h"

static bool
is_loop_push_if(const agx_instr *I)
{
   if (I->nr_srcs < 2 || I->invert_cond)
      return false;

   if (I->src[0].type != AGX_INDEX_IMMEDIATE || I->src[0].value != 0 ||
       I->src[1].type != AGX_INDEX_IMMEDIATE || I->src[1].value != 0)
      return false;

   if (I->op == AGX_OPCODE_IF_ICMP)
      return I->icond == AGX_ICOND_UEQ;

   if (I->op == AGX_OPCODE_IF_FCMP)
      return I->fcond == AGX_FCOND_EQ;

   return false;
}

static bool
is_async_producer(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_STACK_LOAD:
   case AGX_OPCODE_ATOMIC:
   case AGX_OPCODE_LOCAL_ATOMIC:
   case AGX_OPCODE_INTERSECT_RAY_GEN1:
   case AGX_OPCODE_CONTINUE_RAY_GEN1:
   case AGX_OPCODE_INTERSECT_RAY_M5:
   case AGX_OPCODE_CONTINUE_RAY_M5:
   case AGX_OPCODE_ENTER_QUERY_M5:
   case AGX_OPCODE_SCS_LOAD_AGX3:
   case AGX_OPCODE_SCS_LOAD_UNIFORM_INDEXED_AGX3:
   case AGX_OPCODE_SCS_LOAD_REGISTER_INDEXED_AGX3:
      return true;
   default:
      return false;
   }
}

static bool
is_unconditional_else(const agx_instr *I)
{
   if (I->nest != 1 || I->nr_srcs < 2 || I->invert_cond)
      return false;

   if (I->src[0].type != AGX_INDEX_IMMEDIATE || I->src[0].value != 0 ||
       I->src[1].type != AGX_INDEX_IMMEDIATE || I->src[1].value != 0)
      return false;

   if (I->op == AGX_OPCODE_ELSE_FCMP)
      return I->fcond == AGX_FCOND_EQ;

   if (I->op == AGX_OPCODE_ELSE_ICMP)
      return I->icond == AGX_ICOND_UEQ;

   return false;
}

static bool
is_cross_lane_or_barrier(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_QUAD_REDUCE:
   case AGX_OPCODE_SIMD_REDUCE:
   case AGX_OPCODE_QUAD_PREFIX:
   case AGX_OPCODE_SIMD_PREFIX:
   case AGX_OPCODE_QUAD_SHUFFLE:
   case AGX_OPCODE_QUAD_SHUFFLE_XOR:
   case AGX_OPCODE_QUAD_SHUFFLE_UP:
   case AGX_OPCODE_QUAD_SHUFFLE_DOWN:
   case AGX_OPCODE_SHUFFLE:
   case AGX_OPCODE_SHUFFLE_XOR:
   case AGX_OPCODE_SHUFFLE_UP:
   case AGX_OPCODE_SHUFFLE_DOWN:
   case AGX_OPCODE_QUAD_BALLOT:
   case AGX_OPCODE_BALLOT:
   case AGX_OPCODE_ICMP_QUAD_BALLOT:
   case AGX_OPCODE_FCMP_QUAD_BALLOT:
   case AGX_OPCODE_ICMP_BALLOT:
   case AGX_OPCODE_FCMP_BALLOT:
   case AGX_OPCODE_SIMD_MATRIX_FMADD32:
   case AGX_OPCODE_SIMD_MATRIX_FMADD16:
   case AGX_OPCODE_MATMAD8_AGX3:
   case AGX_OPCODE_MATMAD16_AGX3:
   case AGX_OPCODE_THREADGROUP_BARRIER:
   case AGX_OPCODE_SCOPED_BARRIER_AGX3:
   case AGX_OPCODE_RT_BARRIER_GEN1:
      return true;
   default:
      return false;
   }
}

static bool
is_else_scan_stopper(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_IF_ICMP:
   case AGX_OPCODE_IF_FCMP:
   case AGX_OPCODE_ELSE_ICMP:
   case AGX_OPCODE_ELSE_FCMP:
   case AGX_OPCODE_WHILE_ICMP:
   case AGX_OPCODE_WHILE_FCMP:
   case AGX_OPCODE_BREAK:
   case AGX_OPCODE_BREAK_IF_ICMP:
   case AGX_OPCODE_BREAK_IF_FCMP:
   case AGX_OPCODE_JMP_EXEC_ANY:
   case AGX_OPCODE_JMP_EXEC_NONE:
   case AGX_OPCODE_JMP_EXEC_NONE_AFTER:
   case AGX_OPCODE_POP_EXEC:
   case AGX_OPCODE_BEGIN_CF:
   case AGX_OPCODE_STOP:
   case AGX_OPCODE_TRAP:
   case AGX_OPCODE_THREADGROUP_BARRIER:
   case AGX_OPCODE_SCOPED_BARRIER_AGX3:
      return true;
   default:
      return false;
   }
}

static bool
is_hoistable_else_instr(const agx_instr *I)
{
   if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_REGISTER ||
       I->dest[0].memory || I->saturate)
      return false;

   if (I->agx3_inline_stage || I->agx3_tex_coord_stage ||
       I->agx3_tex_coord_start || I->agx3_tex_coords_staged)
      return false;

   unsigned dst = I->dest[0].value;
   unsigned dst_cnt = agx_index_size_16(I->dest[0]);
   if (!dst_cnt || dst + dst_cnt > AGX_NUM_REGS)
      return false;

   if (I->op == AGX_OPCODE_MOV_IMM)
      return I->nr_srcs == 0;

   if (I->op == AGX_OPCODE_MOV) {
      if (I->nr_srcs != 1 || I->src[0].abs || I->src[0].neg || I->src[0].memory)
         return false;

      if (I->src[0].type == AGX_INDEX_IMMEDIATE ||
          I->src[0].type == AGX_INDEX_UNIFORM)
         return true;

      if (I->src[0].type == AGX_INDEX_REGISTER) {
         unsigned src = I->src[0].value;
         unsigned src_cnt = agx_index_size_16(I->src[0]);
         return src_cnt && src + src_cnt <= AGX_NUM_REGS;
      }
   }

   return false;
}

static void
mark_instr_rw(const agx_instr *I, BITSET_WORD *reads, BITSET_WORD *writes)
{
   agx_foreach_reg_src(I, s) {
      unsigned reg = I->src[s].value;
      unsigned cnt = agx_index_size_16(I->src[s]);
      if (cnt && reg + cnt <= AGX_NUM_REGS)
         BITSET_SET_COUNT(reads, reg, cnt);
   }
   agx_foreach_reg_dest(I, d) {
      unsigned reg = I->dest[d].value;
      unsigned cnt = agx_index_size_16(I->dest[d]);
      if (cnt && reg + cnt <= AGX_NUM_REGS)
         BITSET_SET_COUNT(writes, reg, cnt);
   }
}

/*
 * Pre-initialize trivial else-branch register definitions (e.g., PHI zero-fills
 * like `r40 = mov_imm #0` emitted in an else arm) before the matching `if_*`
 * when their destinations are neither read by the branch condition nor live-in
 * to the `then` arm.
 *
 * When a conditional texture sample or device load writes `rX` in `then` and
 * the `else` arm writes `rX = 0`, AGX3's scoreboard must attach a WAW wait on
 * the `then` async slot to the `else` write, serializing back-to-back
 * conditional textures across divergent warps. Pre-initializing `rX` before
 * `if_*` preserves exact per-lane semantics (inactive `else` lanes keep the
 * pre-initialized value throughout `then`, while `then` lanes never observe
 * it because `rX` is not live-in to `then`), removes the WAW stall, and lets
 * agx_opt_empty_else() eliminate the now-empty `else` block altogether.
 */
void
agx_opt_preinit_else(agx_context *ctx)
{
   if (list_is_empty(&ctx->blocks) || list_is_singular(&ctx->blocks))
      return;

   bool progress = true;
   for (unsigned iter = 0; iter < 8 && progress; ++iter) {
      progress = false;
      agx_postra_liveness(ctx);

      agx_foreach_block(ctx, first_block) {
         if (list_is_empty(&first_block->instructions))
            continue;

         agx_instr *if_I = agx_last_instr(first_block);
         if ((if_I->op != AGX_OPCODE_IF_ICMP &&
              if_I->op != AGX_OPCODE_IF_FCMP) ||
             if_I->nest != 1 || is_loop_push_if(if_I))
            continue;

         agx_block *then_block = first_block->successors[0];
         agx_block *else_block = first_block->successors[1];
         if (!then_block || !else_block || then_block == else_block ||
             if_I->target != else_block)
            continue;
         if (first_block->link.next == &ctx->blocks ||
             agx_next_block(first_block) != then_block)
            continue;
         if (agx_num_predecessors(else_block) != 1 ||
             list_is_empty(&else_block->instructions))
            continue;

         agx_block *sole_pred = NULL;
         agx_foreach_predecessor(else_block, pred)
            sole_pred = *pred;
         if (sole_pred != first_block)
            continue;

         agx_instr *else_I = agx_first_instr(else_block);
         if (!is_unconditional_else(else_I))
            continue;

         /* Walk the `then` region in program order from then_block up to
          * else_block, checking for cross-lane ops/barriers and collecting
          * async producer destinations. */
         bool found_else = false;
         bool then_unsafe = false;
         bool then_has_async = false;
         BITSET_DECLARE(then_async_dests, AGX_NUM_REGS);
         BITSET_ZERO(then_async_dests);

         for (agx_block *b = then_block; &b->link != &ctx->blocks;
              b = agx_next_block(b)) {
            if (b == else_block) {
               found_else = true;
               break;
            }
            agx_foreach_instr_in_block(b, T) {
               if (is_cross_lane_or_barrier(T)) {
                  then_unsafe = true;
                  break;
               }
               if (is_async_producer(T)) {
                  then_has_async = true;
                  agx_foreach_reg_dest(T, d) {
                     unsigned reg = T->dest[d].value;
                     unsigned cnt = agx_index_size_16(T->dest[d]);
                     if (cnt && reg + cnt <= AGX_NUM_REGS)
                        BITSET_SET_COUNT(then_async_dests, reg, cnt);
                  }
               }
            }
            if (then_unsafe)
               break;
         }

         if (!found_else || then_unsafe)
            continue;

         BITSET_DECLARE(if_cond_reads, AGX_NUM_REGS);
         BITSET_ZERO(if_cond_reads);
         agx_foreach_reg_src(if_I, s) {
            unsigned reg = if_I->src[s].value;
            unsigned cnt = agx_index_size_16(if_I->src[s]);
            if (cnt && reg + cnt <= AGX_NUM_REGS)
               BITSET_SET_COUNT(if_cond_reads, reg, cnt);
         }

         /* Avoid hoisting a GPR-to-GPR move whose source is produced by an
          * async op in first_block, so we don't stall `then` on an async load
          * only needed by `else`. */
         BITSET_DECLARE(first_async_dests, AGX_NUM_REGS);
         BITSET_ZERO(first_async_dests);
         agx_foreach_instr_in_block(first_block, F) {
            if (is_async_producer(F)) {
               agx_foreach_reg_dest(F, d) {
                  unsigned reg = F->dest[d].value;
                  unsigned cnt = agx_index_size_16(F->dest[d]);
                  if (cnt && reg + cnt <= AGX_NUM_REGS)
                     BITSET_SET_COUNT(first_async_dests, reg, cnt);
               }
            }
         }

         agx_instr *last_else = agx_last_instr(else_block);
         bool ends_at_pop =
            last_else != else_I && last_else->op == AGX_OPCODE_POP_EXEC &&
            last_else->nest == 1;

         /* Pass 1: check if every instruction between else_I and pop_exec can
          * be hoisted (emptying the entire else block for agx_opt_empty_else). */
         bool can_empty = ends_at_pop;
         unsigned nr_full = 0;
         if (can_empty) {
            agx_foreach_instr_in_block(else_block, I) {
               if (I == else_I || I == last_else)
                  continue;
               if (!is_hoistable_else_instr(I)) {
                  can_empty = false;
                  break;
               }
               unsigned dst = I->dest[0].value;
               unsigned dst_cnt = agx_index_size_16(I->dest[0]);
               if (BITSET_TEST_COUNT(if_cond_reads, dst, dst_cnt) ||
                   BITSET_TEST_COUNT(then_block->reg_live_in, dst, dst_cnt)) {
                  can_empty = false;
                  break;
               }
               if (I->op == AGX_OPCODE_MOV &&
                   I->src[0].type == AGX_INDEX_REGISTER) {
                  unsigned src = I->src[0].value;
                  unsigned src_cnt = agx_index_size_16(I->src[0]);
                  if (BITSET_TEST_COUNT(first_async_dests, src, src_cnt)) {
                     can_empty = false;
                     break;
                  }
               }
               nr_full++;
            }
         }

         if (can_empty && nr_full > 0 && (then_has_async || nr_full <= 4)) {
            agx_foreach_instr_in_block_safe(else_block, I) {
               if (I == else_I || I == last_else)
                  continue;
               list_del(&I->link);
               list_addtail(&I->link, &if_I->link);
               if (I->nr_srcs > 0) {
                  I->src[0].kill = false;
                  I->src[0].cache = false;
                  I->src[0].discard = false;
               }
               progress = true;
            }
            continue;
         }

         /* Pass 2: else block remains non-empty, so only hoist pure defs that
          * directly eliminate a WAW stall on an async producer in `then`. */
         if (!then_has_async)
            continue;

         BITSET_DECLARE(unhoisted_reads, AGX_NUM_REGS);
         BITSET_DECLARE(unhoisted_writes, AGX_NUM_REGS);
         BITSET_ZERO(unhoisted_reads);
         BITSET_ZERO(unhoisted_writes);

         agx_foreach_instr_in_block_safe(else_block, I) {
            if (I == else_I)
               continue;
            if (is_else_scan_stopper(I))
               break;

            bool hoist = false;
            if (is_hoistable_else_instr(I)) {
               unsigned dst = I->dest[0].value;
               unsigned dst_cnt = agx_index_size_16(I->dest[0]);
               if (BITSET_TEST_COUNT(then_async_dests, dst, dst_cnt) &&
                   !BITSET_TEST_COUNT(if_cond_reads, dst, dst_cnt) &&
                   !BITSET_TEST_COUNT(then_block->reg_live_in, dst, dst_cnt) &&
                   !BITSET_TEST_COUNT(unhoisted_reads, dst, dst_cnt) &&
                   !BITSET_TEST_COUNT(unhoisted_writes, dst, dst_cnt)) {
                  hoist = true;
                  if (I->op == AGX_OPCODE_MOV &&
                      I->src[0].type == AGX_INDEX_REGISTER) {
                     unsigned src = I->src[0].value;
                     unsigned src_cnt = agx_index_size_16(I->src[0]);
                     if (BITSET_TEST_COUNT(unhoisted_writes, src, src_cnt) ||
                         BITSET_TEST_COUNT(first_async_dests, src, src_cnt))
                        hoist = false;
                  }
               }
            }

            if (hoist) {
               list_del(&I->link);
               list_addtail(&I->link, &if_I->link);
               if (I->nr_srcs > 0) {
                  I->src[0].kill = false;
                  I->src[0].cache = false;
                  I->src[0].discard = false;
               }
               progress = true;
            } else {
               mark_instr_rw(I, unhoisted_reads, unhoisted_writes);
            }
         }
      }
   }
}

/*
 * Detect blocks with the sole contents:
 *
 *    else n=1
 *    pop_exec n=1
 *
 * The else instruction is a no-op. To see that, consider the pseudocode for the
 * sequence of operations "else n=1; pop_exec n=1":
 *
 *   # else n=1
 *   if r0l == 0:
 *     r0l = 1
 *   elif r0l == 1:
 *     if [...]:
 *       r0l = 0
 *     else:
 *       r0l = 1
 *   exec_mask[thread] = (r0l == 0)
 *
 *   # pop_exec n=1
 *   if r0l > 0:
 *     r0l -= 1
 *   exec_mask[thread] = (r0l == 0)
 *
 * That logic code simplifies to:
 *
 *   if r0l > 0:
 *     r0l = r0l - 1
 *   exec_mask[thread] = (r0l == 0)
 *
 * which is just "pop_exec n=1".
 *
 * Therefore, this pass detects these blocks and deletes the else instruction.
 * This has the effect of removing empty else blocks. Logically, that creates
 * critical edges, so this pass can only run late (post-RA).
 *
 * The pass itself uses a simple state machine for pattern matching.
 */

enum block_state {
   STATE_ELSE = 0,
   STATE_POP_EXEC,
   STATE_DONE,

   /* Must be last */
   STATE_NONE,
};

static enum block_state
state_for_instr(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_ELSE_ICMP:
   case AGX_OPCODE_ELSE_FCMP:
      return (I->nest == 1) ? STATE_ELSE : STATE_NONE;

   case AGX_OPCODE_POP_EXEC:
      return (I->nest == 1) ? STATE_POP_EXEC : STATE_NONE;

   default:
      return STATE_NONE;
   }
}

static bool
match_block(agx_block *blk)
{
   enum block_state state = STATE_ELSE;

   agx_foreach_instr_in_block(blk, I) {
      if (state_for_instr(I) == state)
         state++;
      else
         return false;
   }

   return (state == STATE_DONE);
}

void
agx_opt_empty_else(agx_context *ctx)
{
   if (list_is_empty(&ctx->blocks) || list_is_singular(&ctx->blocks))
      return;

   agx_foreach_block(ctx, blk) {
      if (match_block(blk)) {
         agx_instr *else_instr = agx_first_instr(blk);
         assert(state_for_instr(else_instr) == STATE_ELSE && "block matched");

         agx_remove_instruction(else_instr);
      }
   }
}
