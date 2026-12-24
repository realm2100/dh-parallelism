package com.dhparallelism.mixin;

import com.dhparallelism.generator.VirtualLodService;
import com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2;
import com.seibel.distanthorizons.core.file.fullDatafile.V2.FullDataSourceProviderV2;
import com.seibel.distanthorizons.core.file.fullDatafile.V2.FullDataUpdatePropagatorV2;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

/**
 * Ensures {@link FullDataUpdatePropagatorV2} parent/child downsampling reads raw SQLite rather
 * than virtual GPU sections, so only real visited ({@code LIGHT}) chunks propagate and persist.
 */
@Mixin(value = FullDataUpdatePropagatorV2.class, remap = false)
public abstract class FullDataUpdatePropagatorV2Mixin {
    @Redirect(
            method = {"lambda$runParentUpdates$1", "lambda$runChildUpdates$0"},
            at = @At(
                    value = "INVOKE",
                    target = "Lcom/seibel/distanthorizons/core/file/fullDatafile/V2/FullDataSourceProviderV2;get(J)Lcom/seibel/distanthorizons/core/dataObjects/fullData/sources/FullDataSourceV2;"
            )
    )
    private FullDataSourceV2 dhParallelism$readRawSqliteForPropagation(
            FullDataSourceProviderV2 targetProvider,
            long pos
    ) {
        VirtualLodService.enterRawSqliteRead();
        try {
            return targetProvider.get(pos);
        } finally {
            VirtualLodService.exitRawSqliteRead();
        }
    }
}
