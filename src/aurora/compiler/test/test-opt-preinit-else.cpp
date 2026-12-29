/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

#include "compiler/nir/nir_builder.h"

namespace {

static agx_builder *
make_postra_builder(void *mem, struct agx_shader_key *key)
{
   agx_builder *b = agx_test_builder(mem);
   memset(key, 0, sizeof(*key));
   key->dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key->dev.chip = AGX_CHIP_G15S;
   b->shader->key = key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;
   return b;
}

static unsigned
count_else_ops(agx_context *ctx)
{
   unsigned n = 0;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_ELSE_FCMP || I->op == AGX_OPCODE_ELSE_ICMP)
         n++;
   }
   return n;
}

static unsigned
count_mov_imm_in_block(agx_block *blk)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(blk, I) {
      if (I->op == AGX_OPCODE_MOV_IMM)
         n++;
   }
   return n;
}

static void
wire_diamond(agx_builder *b, agx_block **out_entry, agx_block **out_then,
             agx_block **out_else, agx_block **out_merge, agx_index cond_reg)
{
   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_blk = agx_test_block(b->shader);
   agx_block *else_blk = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_blk);
   agx_block_add_successor(entry, else_blk);
   agx_block_add_successor(then_blk, merge);
   agx_block_add_successor(else_blk, merge);

   b->cursor = agx_after_block(entry);
   agx_if_icmp(b, cond_reg, agx_zero(), 1, AGX_ICOND_UEQ, true, else_blk);

   b->cursor = agx_after_block(else_blk);
   agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, merge);

   *out_entry = entry;
   *out_then = then_blk;
   *out_else = else_blk;
   *out_merge = merge;
}

TEST(OptPreinitElse, HoistsZeroFillAndEmptiesElse)
{
   void *mem = ralloc_context(NULL);
   struct agx_shader_key key;
   agx_builder *b = make_postra_builder(mem, &key);

   agx_block *entry, *then_blk, *else_blk, *merge;
   wire_diamond(b, &entry, &then_blk, &else_blk, &merge,
                agx_register(4, AGX_SIZE_32));

   b->cursor = agx_after_block(then_blk);
   agx_device_load_to(b, agx_register(10, AGX_SIZE_32),
                      agx_uniform(0, AGX_SIZE_64), agx_zero(), AGX_FORMAT_I32,
                      BITFIELD_MASK(1), 0, false);

   b->cursor = agx_after_block(else_blk);
   agx_mov_imm_to(b, agx_register(10, AGX_SIZE_32), 0);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(merge);
   agx_unit_test(b, agx_register(10, AGX_SIZE_32));

   agx_opt_preinit_else(b->shader);
   agx_opt_empty_else(b->shader);

   EXPECT_EQ(count_else_ops(b->shader), 0u);
   EXPECT_EQ(count_mov_imm_in_block(entry), 1u);
   EXPECT_EQ(count_mov_imm_in_block(else_blk), 0u);
   ralloc_free(mem);
}

TEST(OptPreinitElse, DoesNotHoistIfConditionRead)
{
   void *mem = ralloc_context(NULL);
   struct agx_shader_key key;
   agx_builder *b = make_postra_builder(mem, &key);

   agx_block *entry, *then_blk, *else_blk, *merge;
   wire_diamond(b, &entry, &then_blk, &else_blk, &merge,
                agx_register(4, AGX_SIZE_32));

   b->cursor = agx_after_block(then_blk);
   agx_device_load_to(b, agx_register(4, AGX_SIZE_32),
                      agx_uniform(0, AGX_SIZE_64), agx_zero(), AGX_FORMAT_I32,
                      BITFIELD_MASK(1), 0, false);

   b->cursor = agx_after_block(else_blk);
   agx_mov_imm_to(b, agx_register(4, AGX_SIZE_32), 0);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(merge);
   agx_unit_test(b, agx_register(4, AGX_SIZE_32));

   agx_opt_preinit_else(b->shader);
   agx_opt_empty_else(b->shader);

   EXPECT_EQ(count_else_ops(b->shader), 1u);
   EXPECT_EQ(count_mov_imm_in_block(entry), 0u);
   EXPECT_EQ(count_mov_imm_in_block(else_blk), 1u);
   ralloc_free(mem);
}

TEST(OptPreinitElse, DoesNotHoistThenLiveIn)
{
   void *mem = ralloc_context(NULL);
   struct agx_shader_key key;
   agx_builder *b = make_postra_builder(mem, &key);

   agx_block *entry, *then_blk, *else_blk, *merge;
   wire_diamond(b, &entry, &then_blk, &else_blk, &merge,
                agx_register(4, AGX_SIZE_32));

   b->cursor = agx_after_block(then_blk);
   agx_unit_test(b, agx_register(10, AGX_SIZE_32));
   agx_device_load_to(b, agx_register(10, AGX_SIZE_32),
                      agx_uniform(0, AGX_SIZE_64), agx_zero(), AGX_FORMAT_I32,
                      BITFIELD_MASK(1), 0, false);

   b->cursor = agx_after_block(else_blk);
   agx_mov_imm_to(b, agx_register(10, AGX_SIZE_32), 0);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(merge);
   agx_unit_test(b, agx_register(10, AGX_SIZE_32));

   agx_opt_preinit_else(b->shader);
   agx_opt_empty_else(b->shader);

   EXPECT_EQ(count_else_ops(b->shader), 1u);
   EXPECT_EQ(count_mov_imm_in_block(entry), 0u);
   EXPECT_EQ(count_mov_imm_in_block(else_blk), 1u);
   ralloc_free(mem);
}

TEST(OptPreinitElse, DoesNotHoistAcrossCrossLaneOp)
{
   void *mem = ralloc_context(NULL);
   struct agx_shader_key key;
   agx_builder *b = make_postra_builder(mem, &key);

   agx_block *entry, *then_blk, *else_blk, *merge;
   wire_diamond(b, &entry, &then_blk, &else_blk, &merge,
                agx_register(4, AGX_SIZE_32));

   b->cursor = agx_after_block(then_blk);
   agx_device_load_to(b, agx_register(10, AGX_SIZE_32),
                      agx_uniform(0, AGX_SIZE_64), agx_zero(), AGX_FORMAT_I32,
                      BITFIELD_MASK(1), 0, false);
   agx_quad_shuffle_xor_to(b, agx_register(12, AGX_SIZE_32),
                           agx_register(10, AGX_SIZE_32), agx_immediate(1));

   b->cursor = agx_after_block(else_blk);
   agx_mov_imm_to(b, agx_register(10, AGX_SIZE_32), 0);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(merge);
   agx_unit_test(b, agx_register(10, AGX_SIZE_32));
   agx_unit_test(b, agx_register(12, AGX_SIZE_32));

   agx_opt_preinit_else(b->shader);
   agx_opt_empty_else(b->shader);

   EXPECT_EQ(count_else_ops(b->shader), 1u);
   EXPECT_EQ(count_mov_imm_in_block(entry), 0u);
   EXPECT_EQ(count_mov_imm_in_block(else_blk), 1u);
   ralloc_free(mem);
}

TEST(OptPreinitElse, DoesNotHoistMovFromFirstBlockAsync)
{
   void *mem = ralloc_context(NULL);
   struct agx_shader_key key;
   agx_builder *b = make_postra_builder(mem, &key);

   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_blk = agx_test_block(b->shader);
   agx_block *else_blk = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_blk);
   agx_block_add_successor(entry, else_blk);
   agx_block_add_successor(then_blk, merge);
   agx_block_add_successor(else_blk, merge);

   b->cursor = agx_after_block(entry);
   agx_device_load_to(b, agx_register(14, AGX_SIZE_32),
                      agx_uniform(0, AGX_SIZE_64), agx_zero(), AGX_FORMAT_I32,
                      BITFIELD_MASK(1), 0, false);
   agx_if_icmp(b, agx_register(4, AGX_SIZE_32), agx_zero(), 1, AGX_ICOND_UEQ,
               true, else_blk);

   b->cursor = agx_after_block(then_blk);
   agx_device_load_to(b, agx_register(10, AGX_SIZE_32),
                      agx_uniform(4, AGX_SIZE_64), agx_zero(), AGX_FORMAT_I32,
                      BITFIELD_MASK(1), 0, false);

   b->cursor = agx_after_block(else_blk);
   agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, merge);
   agx_mov_to(b, agx_register(10, AGX_SIZE_32), agx_register(14, AGX_SIZE_32));
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(merge);
   agx_unit_test(b, agx_register(10, AGX_SIZE_32));

   agx_opt_preinit_else(b->shader);
   agx_opt_empty_else(b->shader);

   EXPECT_EQ(count_else_ops(b->shader), 1u);
   ralloc_free(mem);
}

TEST(OptPreinitElse, RASoftAvoidanceSteersOffCondRegAndEmptiesElse)
{
   void *mem = ralloc_context(NULL);
   struct agx_shader_key key;
   agx_builder *b = make_postra_builder(mem, &key);

   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_blk = agx_test_block(b->shader);
   agx_block *else_blk = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_blk);
   agx_block_add_successor(entry, else_blk);
   agx_block_add_successor(then_blk, merge);
   agx_block_add_successor(else_blk, merge);

   b->cursor = agx_after_block(entry);
   /* cond dies at if_icmp; keep high-water mark above cond with a transient
    * value that dies before the branch so a free hole exists below HWM. */
   agx_index cond = agx_mov_imm(b, 32, 1);
   agx_index hole = agx_mov_imm(b, 32, 2);
   agx_index keep = agx_mov_imm(b, 32, 3);
   agx_unit_test(b, hole);
   agx_if_icmp(b, cond, agx_zero(), 1, AGX_ICOND_UEQ, true, else_blk);

   b->cursor = agx_after_block(then_blk);
   agx_index ld = agx_temp(b->shader, AGX_SIZE_32);
   agx_device_load_to(b, ld, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                      AGX_FORMAT_I32, BITFIELD_MASK(1), 0, false);

   b->cursor = agx_after_block(else_blk);
   agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, merge);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(merge);
   agx_index merged = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi = agx_phi_to(b, merged, 2);
   phi->src[0] = ld;
   phi->src[1] = agx_zero();
   agx_unit_test(b, merged);
   agx_unit_test(b, keep);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   agx_opt_preinit_else(b->shader);
   agx_opt_empty_else(b->shader);

   EXPECT_EQ(count_else_ops(b->shader), 0u);
   ralloc_free(mem);
}

static void
compile_cond_load_cluster(enum agx_chip chip, enum agx_isa_encoding enc)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cond_load_cluster");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *lane = nir_u2u64(&b, nir_load_subgroup_invocation(&b));
   nir_def *base = nir_iadd(&b, in_addr, nir_ishl_imm(&b, lane, 4));

   nir_def *ids = nir_load_global(&b, 4, 32, base, .align_mul = 16);
   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_def *acc = zero;

   for (unsigned k = 0; k < 3; ++k) {
      nir_def *id = nir_channel(&b, ids, k);
      nir_def *valid = nir_ine_imm(&b, id, 0xffffu);
      nir_def *val_then = NULL;
      nir_push_if(&b, valid);
      {
         nir_def *off = nir_ishl_imm(&b, nir_u2u64(&b, id), 2);
         val_then = nir_load_global(&b, 1, 32, nir_iadd(&b, in_addr, off),
                                    .align_mul = 4);
      }
      nir_pop_if(&b, NULL);
      nir_def *val = nir_if_phi(&b, val_then, zero);
      acc = nir_fadd(&b, acc, val);
   }

   nir_store_global(&b, acc, nir_iadd(&b, out_addr, nir_ishl_imm(&b, lane, 2)),
                    .align_mul = 4);

   struct agx_shader_key key = {};
   key.dev.chip = chip;
   key.dev.encoding = enc;
   key.reserved_preamble = 16;

   if (enc != AGX_ISA_ENCODING_AGX2)
      agx_preprocess_nir_g17p(b.shader);
   else
      agx_preprocess_nir(b.shader);

   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   free(part.binary);
   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}

TEST(OptPreinitElse, EndToEndCondLoadClusterCompilesCleanly)
{
   compile_cond_load_cluster(AGX_CHIP_G15S, AGX_ISA_ENCODING_AGX3B);
   compile_cond_load_cluster(AGX_CHIP_G17G, AGX_ISA_ENCODING_AGX3C);
   compile_cond_load_cluster(AGX_CHIP_G14G, AGX_ISA_ENCODING_AGX2);
}

} // namespace
